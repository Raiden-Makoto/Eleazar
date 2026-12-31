from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import mlx.core as mx  # type: ignore
import mlx.nn as nn  # type: ignore
import mlx.optimizers as optim  # type: ignore
import numpy as np
from rdkit import Chem  # type: ignore
from rdkit.Chem import BRICS  # type: ignore
from rich.console import Console

from de_novo.reinvent_mlx import ReinventPrior
from de_novo.scoring import (
    DEFAULT_DE_NOVO_DIR,
    clean_canonical_smiles,
    compute_morgan_fp,
    compute_mpo_reward,
    dock_smiles_batch,
    evaluate_medchem_admet,
    max_tanimoto,
)

DEFAULT_PRIORS_DIR = DEFAULT_DE_NOVO_DIR / "priors"


def _trim_to_eos(raw_ids: list[int], eos_id: int) -> list[int]:
    """Keep [BOS, ..., first EOS] so pad_batch builds an exact loss mask."""
    for idx in range(1, len(raw_ids)):
        if raw_ids[idx] == eos_id:
            return raw_ids[: idx + 1]
    return raw_ids + [eos_id]


def _generate_polished_analogs(
    top_smiles: list[str],
    existing_smiles: set[str],
    known_fps: list[Any],
    max_analogs: int = 100,
    seed: int = 42,
) -> list[str]:
    """Generate single-point aromatic bioisosteres & BRICS recombinations of top RL leads."""
    rng = random.Random(seed)
    candidates: set[str] = set()
    substituents = ["F", "C", "OC", "Cl", "C#N"]

    for smi in top_smiles[:15]:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        arom_ch = [
            a.GetIdx()
            for a in mol.GetAtoms()
            if a.GetIsAromatic() and a.GetAtomicNum() == 6 and a.GetTotalNumHs() >= 1
        ]
        rng.shuffle(arom_ch)
        for idx in arom_ch[:4]:
            for sub_smi in substituents:
                sub_mol = Chem.MolFromSmiles(sub_smi)
                if sub_mol is None:
                    continue
                rw = Chem.RWMol(Chem.CombineMols(mol, sub_mol))
                sub_idx = mol.GetNumAtoms()
                rw.AddBond(idx, sub_idx, Chem.BondType.SINGLE)
                try:
                    Chem.SanitizeMol(rw)
                    out_smi = Chem.MolToSmiles(rw, canonical=True, isomericSmiles=False)
                except Exception:  # noqa: BLE001
                    continue
                if out_smi not in existing_smiles:
                    candidates.add(out_smi)

    frags: set[str] = set()
    for smi in top_smiles[:12]:
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            frags.update(BRICS.BRICSDecompose(mol))
    frag_mols = [Chem.MolFromSmiles(f) for f in sorted(frags)[:24]]
    frag_mols = [m for m in frag_mols if m is not None]
    if len(frag_mols) >= 2:
        gen = BRICS.BRICSBuild(frag_mols, maxDepth=1)
        for idx, mol in enumerate(gen):
            if idx >= 180:
                break
            try:
                Chem.SanitizeMol(mol)
                out_smi = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=False)
                if out_smi not in existing_smiles:
                    candidates.add(out_smi)
            except Exception:  # noqa: BLE001
                continue

    kept: list[str] = []
    cand_list = sorted(candidates)
    rng.shuffle(cand_list)
    for smi in cand_list:
        metrics = evaluate_medchem_admet(smi)
        if metrics is None or not metrics["passes_hard_filter"]:
            continue
        mol = Chem.MolFromSmiles(metrics["smiles"])
        if mol is None:
            continue
        fp = compute_morgan_fp(mol)
        if max_tanimoto(fp, known_fps) < 0.70:
            kept.append(metrics["smiles"])
            if len(kept) >= max_analogs:
                break
    return kept


def run_mlx_smiles_rl(
    corpus_path: Path = DEFAULT_DE_NOVO_DIR / "corpus.json",
    priors_dir: Path = DEFAULT_PRIORS_DIR,
    output_dir: Path = DEFAULT_DE_NOVO_DIR,
    rl_steps: int = 25,
    batch_size: int = 48,
    sigma: float = 60.0,
    lr: float = 1e-4,
    temperature: float = 1.0,
    polish_analogs: int = 100,
    seed: int = 42,
) -> dict[str, Any]:
    """Steer the ported pretrained REINVENT4 ChEMBL prior toward TGFBR1 (9J9D)."""
    console = Console()
    mx.random.seed(seed)
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    weights_path = priors_dir / "reinvent_prior_mlx.safetensors"
    config_path = priors_dir / "reinvent_prior_config.json"
    if not weights_path.exists() or not config_path.exists():
        raise FileNotFoundError(
            f"Ported REINVENT4 prior not found in {priors_dir}. "
            "Run `python -m de_novo.port_reinvent_prior` first."
        )

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    known_smiles: list[str] = list(corpus["tgfbr1_known_smiles"])
    known_inchikeys: set[str] = set(corpus["tgfbr1_known_inchikeys"])
    known_fps = [
        compute_morgan_fp(m)
        for s in known_smiles
        if (m := Chem.MolFromSmiles(s)) is not None
    ]

    agent_weights_path = output_dir / "agent_weights.safetensors"
    rl_log_path = output_dir / "rl_log.jsonl"
    candidates_path = output_dir / "rl_candidates.json"

    console.print(
        "[bold cyan]Loading ported pretrained REINVENT4 prior "
        f"from {weights_path.name} (zero prior pretraining)...[/bold cyan]"
    )
    prior, tokenizer = ReinventPrior.from_pretrained(weights_path, config_path)
    prior.eval()
    agent, _ = ReinventPrior.from_pretrained(weights_path, config_path)
    agent.train()
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=0.0)

    def dap_loss_fn(
        model: ReinventPrior,
        tokens: mx.array,
        loss_mask: mx.array,
        target_ll: mx.array,
    ) -> mx.array:
        agent_ll = -model.sequence_nll(tokens, loss_mask)
        return mx.mean((target_ll - agent_ll) ** 2)

    dap_loss_and_grad = nn.value_and_grad(agent, dap_loss_fn)

    vina_cache: dict[str, float | None] = {}
    metrics_cache: dict[str, dict[str, Any]] = {}
    archive: dict[str, dict[str, Any]] = {}
    scaffold_counts: dict[str, int] = defaultdict(int)
    replay_buffer: list[tuple[float, str, list[int]]] = []

    log_lines: list[str] = []
    t0 = time.time()

    console.print(
        f"[bold cyan]REINVENT4 DAP RL steering against TGFBR1 (9J9D) Vina "
        f"({rl_steps} steps, batch={batch_size}, sigma={sigma}, lr={lr:.1e}, "
        f"temp={temperature})...[/bold cyan]"
    )

    for step in range(1, rl_steps + 1):
        sampled, _ = agent.sample(
            batch_size=batch_size,
            tokenizer=tokenizer,
            max_len=128,
            temperature=temperature,
        )
        sampled_np = np.array(sampled, dtype=np.int32)

        step_rows: list[tuple[list[int], str | None, dict[str, Any] | None]] = []
        to_dock: list[str] = []
        seen_to_dock: set[str] = set()

        for row in sampled_np:
            ids = _trim_to_eos(row.tolist(), tokenizer.eos_id)
            raw_smi = tokenizer.decode(ids)
            if not raw_smi:
                step_rows.append((ids, None, None))
                continue
            cleaned = clean_canonical_smiles(raw_smi)
            if cleaned is None:
                step_rows.append((ids, None, None))
                continue
            canon, mol = cleaned
            if canon not in metrics_cache:
                m = evaluate_medchem_admet(canon)
                if m is None:
                    step_rows.append((ids, None, None))
                    continue
                fp = compute_morgan_fp(mol)
                m["max_tanimoto_to_known"] = round(max_tanimoto(fp, known_fps), 4)
                m["exact_known_match"] = m["inchikey"] in known_inchikeys
                metrics_cache[canon] = m
            m = metrics_cache[canon]
            need_dock = (
                m["passes_hard_filter"]
                and (m["max_tanimoto_to_known"] < 0.70)
                and (not m["exact_known_match"])
            )
            if need_dock and canon not in vina_cache and canon not in seen_to_dock:
                to_dock.append(canon)
                seen_to_dock.add(canon)
            step_rows.append((ids, canon, m))

        if to_dock:
            affs = dock_smiles_batch(
                to_dock,
                receptor_gene="TGFBR1",
                exhaustiveness=4,
                num_modes=3,
                max_workers=4,
                cpu_per_job=2,
                num_confs=1,
                seed=seed,
                timeout_s=60,
            )
            for smi, aff in zip(to_dock, affs):
                vina_cache[smi] = aff

        train_seqs: list[list[int]] = []
        train_rewards: list[float] = []
        step_valid = 0
        step_docked_affs: list[float] = []
        step_seen_in_batch: set[str] = set()

        for ids, canon, m in step_rows:
            if canon is None or m is None:
                train_seqs.append(ids)
                train_rewards.append(0.0)
                continue
            step_valid += 1
            if (
                m["exact_known_match"]
                or m["max_tanimoto_to_known"] >= 0.70
                or not m["passes_hard_filter"]
            ):
                reward = 0.05 if m["passes_hard_filter"] else 0.0
            else:
                aff = vina_cache.get(canon)
                reward, breakdown = compute_mpo_reward(
                    aff, m, m["max_tanimoto_to_known"]
                )
                if aff is not None:
                    step_docked_affs.append(aff)
                    scaf = m["murcko_scaffold"]
                    if canon not in archive:
                        archive[canon] = {
                            **m,
                            "vina_rl_affinity_kcal": round(aff, 3),
                            "reward": round(reward, 4),
                            "source": "reinvent4_mlx_rl",
                            **breakdown,
                        }
                        scaffold_counts[scaf] += 1
                        if reward >= 0.45:
                            replay_buffer.append((reward, canon, ids))
                    if scaffold_counts[scaf] > 4 and canon not in step_seen_in_batch:
                        reward *= 0.65
            if canon in step_seen_in_batch:
                reward *= 0.50
            step_seen_in_batch.add(canon)
            train_seqs.append(ids)
            train_rewards.append(reward)

        # Experience replay: mix in up to 8 top novel molecules from archive
        replay_buffer.sort(key=lambda x: -x[0])
        dedup_replay: list[tuple[float, str, list[int]]] = []
        seen_r: set[str] = set()
        for r_val, r_smi, r_ids in replay_buffer:
            if r_smi not in seen_r:
                dedup_replay.append((r_val, r_smi, r_ids))
                seen_r.add(r_smi)
        replay_buffer = dedup_replay[:64]
        if replay_buffer:
            sample_k = min(8, len(replay_buffer))
            for r_val, _, r_ids in rng.sample(replay_buffer[:24], k=sample_k):
                train_seqs.append(r_ids)
                train_rewards.append(r_val)

        tokens_mx, mask_mx = tokenizer.pad_batch(train_seqs)
        rewards_mx = mx.array(train_rewards, dtype=mx.float32)
        prior_ll = mx.stop_gradient(-prior.sequence_nll(tokens_mx, mask_mx))
        target_ll = prior_ll + sigma * rewards_mx

        loss, grads = dap_loss_and_grad(agent, tokens_mx, mask_mx, target_ll)
        grads, _ = optim.clip_grad_norm(grads, 1.0)
        optimizer.update(agent, grads)
        mx.eval(agent.parameters(), optimizer.state, loss)

        mean_aff = (
            float(np.mean(step_docked_affs)) if step_docked_affs else float("nan")
        )
        best_aff = (
            min(a["vina_rl_affinity_kcal"] for a in archive.values())
            if archive
            else float("nan")
        )
        mean_rew = float(np.mean(train_rewards[:batch_size]))
        rec = {
            "step": step,
            "loss": round(float(loss), 3),
            "validity": round(step_valid / batch_size, 3),
            "new_docked": len(to_dock),
            "mean_reward": round(mean_rew, 4),
            "mean_aff": round(mean_aff, 3) if math.isfinite(mean_aff) else None,
            "best_aff": round(best_aff, 3) if math.isfinite(best_aff) else None,
            "archive_size": len(archive),
            "unique_scaffolds": len(scaffold_counts),
            "elapsed_s": round(time.time() - t0, 1),
        }
        log_lines.append(json.dumps(rec))
        console.print(
            f"  [RL {step:02d}/{rl_steps}] valid={rec['validity'] * 100:4.0f}% "
            f"new={rec['new_docked']:2d} rew={rec['mean_reward']:.3f} "
            f"meanAff={rec['mean_aff']} bestAff={rec['best_aff']} "
            f"arch={rec['archive_size']} scaf={rec['unique_scaffolds']} "
            f"({rec['elapsed_s']:.0f}s)"
        )

    agent.save_weights(str(agent_weights_path))
    rl_log_path.write_text("\n".join(log_lines) + "\n", encoding="utf-8")

    # Optional Stage 2.5: Local Bioisostere / BRICS Polish
    if polish_analogs > 0 and archive:
        sorted_rl = sorted(
            archive.values(),
            key=lambda c: (-c["reward"], c["vina_rl_affinity_kcal"]),
        )
        console.print(
            f"\n[bold cyan]Stage 2.5: Bioisostere & BRICS polish around top "
            f"{min(15, len(sorted_rl))} RL leads...[/bold cyan]"
        )
        top_scaf_smiles: list[str] = []
        seen_scaf: set[str] = set()
        for entry in sorted_rl:
            sc = entry["murcko_scaffold"]
            if sc not in seen_scaf:
                top_scaf_smiles.append(entry["smiles"])
                seen_scaf.add(sc)
            if len(top_scaf_smiles) >= 15:
                break

        polish_smiles = _generate_polished_analogs(
            top_smiles=top_scaf_smiles,
            existing_smiles=set(archive.keys()) | set(known_smiles),
            known_fps=known_fps,
            max_analogs=polish_analogs,
            seed=seed,
        )
        console.print(
            f"    Docking {len(polish_smiles)} novel alert-free polished analogs..."
        )
        if polish_smiles:
            polish_affs = dock_smiles_batch(
                polish_smiles,
                receptor_gene="TGFBR1",
                exhaustiveness=4,
                num_modes=3,
                max_workers=4,
                cpu_per_job=2,
                num_confs=1,
                seed=seed,
                timeout_s=60,
            )
            added = 0
            for smi, aff in zip(polish_smiles, polish_affs):
                if aff is None:
                    continue
                m = evaluate_medchem_admet(smi)
                if m is None or not m["passes_hard_filter"]:
                    continue
                if m["inchikey"] in known_inchikeys:
                    continue
                mol = Chem.MolFromSmiles(m["smiles"])
                if mol is None:
                    continue
                fp = compute_morgan_fp(mol)
                tan = round(max_tanimoto(fp, known_fps), 4)
                if tan >= 0.70:
                    continue
                m["max_tanimoto_to_known"] = tan
                m["exact_known_match"] = False
                reward, breakdown = compute_mpo_reward(aff, m, tan)
                archive[m["smiles"]] = {
                    **m,
                    "vina_rl_affinity_kcal": round(aff, 3),
                    "reward": round(reward, 4),
                    "source": "bioisostere_brics_polish",
                    **breakdown,
                }
                added += 1
            console.print(f"    Added {added} polished novel analogs to archive.")

    final_candidates = sorted(
        archive.values(),
        key=lambda c: (-c["reward"], c["vina_rl_affinity_kcal"]),
    )
    out_payload: dict[str, Any] = {
        "prior_source": str(weights_path),
        "rl_steps": rl_steps,
        "batch_size": batch_size,
        "sigma": sigma,
        "lr": lr,
        "temperature": temperature,
        "polish_analogs": polish_analogs,
        "total_archive": len(final_candidates),
        "unique_scaffolds": len({c["murcko_scaffold"] for c in final_candidates}),
        "elapsed_seconds": round(time.time() - t0, 1),
        "candidates": final_candidates,
    }
    candidates_path.write_text(
        json.dumps(out_payload, indent=2) + "\n", encoding="utf-8"
    )
    console.print(
        f"[bold green]Saved {len(final_candidates)} de novo candidates "
        f"({out_payload['unique_scaffolds']} scaffolds) to {candidates_path}[/bold green]"
    )
    return out_payload


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Steer the ported pretrained REINVENT4 ChEMBL prior (MLX .safetensors) "
            "with DAP RL against TGFBR1 (9J9D) AutoDock Vina + ADMET + novelty."
        )
    )
    parser.add_argument(
        "--corpus-path",
        type=Path,
        default=DEFAULT_DE_NOVO_DIR / "corpus.json",
    )
    parser.add_argument("--priors-dir", type=Path, default=DEFAULT_PRIORS_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_DE_NOVO_DIR)
    parser.add_argument("--rl-steps", type=int, default=25)
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--sigma", type=float, default=60.0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--polish-analogs", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    run_mlx_smiles_rl(
        corpus_path=args.corpus_path,
        priors_dir=args.priors_dir,
        output_dir=args.output_dir,
        rl_steps=args.rl_steps,
        batch_size=args.batch_size,
        sigma=args.sigma,
        lr=args.lr,
        temperature=args.temperature,
        polish_analogs=args.polish_analogs,
        seed=args.seed,
    )


if __name__ == "__main__":
    main()
