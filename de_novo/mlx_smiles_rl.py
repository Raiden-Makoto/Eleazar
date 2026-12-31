from __future__ import annotations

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
import selfies as sf  # type: ignore
from rdkit import Chem  # type: ignore
from rdkit.Chem import BRICS  # type: ignore
from rich.console import Console

from de_novo.scoring import (
    DEFAULT_DE_NOVO_DIR,
    clean_canonical_smiles,
    compute_morgan_fp,
    compute_mpo_reward,
    dock_smiles_batch,
    evaluate_medchem_admet,
    max_tanimoto,
)


class SelfiesTokenizer:
    def __init__(self, tokens: list[str] | None = None) -> None:
        specials = ["<PAD>", "<BOS>", "<EOS>"]
        if tokens is None:
            self.vocab = list(specials)
        else:
            unique = sorted(set(tokens) - set(specials))
            self.vocab = specials + unique
        self.token_to_id = {t: i for i, t in enumerate(self.vocab)}
        self.pad_id = self.token_to_id["<PAD>"]
        self.bos_id = self.token_to_id["<BOS>"]
        self.eos_id = self.token_to_id["<EOS>"]

    @staticmethod
    def smiles_to_tokens(smiles: str) -> list[str] | None:
        try:
            sf_str = sf.encoder(smiles)
            if not sf_str:
                return None
            return list(sf.split_selfies(sf_str))
        except Exception:  # noqa: BLE001
            return None

    @classmethod
    def from_smiles(cls, smiles_list: list[str]) -> SelfiesTokenizer:
        all_tokens: list[str] = []
        for smi in smiles_list:
            toks = cls.smiles_to_tokens(smi)
            if toks is not None:
                all_tokens.extend(toks)
        return cls(all_tokens)

    def encode_smiles(self, smiles: str, max_len: int = 128) -> list[int] | None:
        toks = self.smiles_to_tokens(smiles)
        if toks is None:
            return None
        ids = [self.bos_id]
        for t in toks:
            tid = self.token_to_id.get(t)
            if tid is None:
                return None
            ids.append(tid)
        ids.append(self.eos_id)
        if len(ids) > max_len:
            return None
        return ids

    def decode_to_smiles(self, ids: list[int]) -> str:
        toks: list[str] = []
        for i in ids:
            if i == self.bos_id or i == self.pad_id:
                continue
            if i == self.eos_id:
                break
            toks.append(self.vocab[i])
        if not toks:
            return ""
        try:
            return sf.decoder("".join(toks)) or ""
        except Exception:  # noqa: BLE001
            return ""

    def save(self, path: Path) -> None:
        path.write_text(
            json.dumps({"vocab": self.vocab}, indent=2) + "\n", encoding="utf-8"
        )

    @classmethod
    def load(cls, path: Path) -> SelfiesTokenizer:
        data = json.loads(path.read_text(encoding="utf-8"))
        tok = cls()
        tok.vocab = list(data["vocab"])
        tok.token_to_id = {t: i for i, t in enumerate(tok.vocab)}
        tok.pad_id = tok.token_to_id["<PAD>"]
        tok.bos_id = tok.token_to_id["<BOS>"]
        tok.eos_id = tok.token_to_id["<EOS>"]
        return tok


class CausalBlock(nn.Module):
    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.norm1 = nn.RMSNorm(d_model)
        self.attn = nn.MultiHeadAttention(d_model, n_heads)
        self.drop1 = nn.Dropout(dropout)
        self.norm2 = nn.RMSNorm(d_model)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)
        self.drop2 = nn.Dropout(dropout)

    def __call__(self, x: mx.array, mask: mx.array) -> mx.array:
        h = self.norm1(x)
        h = self.attn(h, h, h, mask=mask)
        x = x + self.drop1(h)
        h = self.norm2(x)
        h = self.fc2(nn.gelu(self.fc1(h)))
        return x + self.drop2(h)


class SmilesGPT(nn.Module):
    def __init__(
        self,
        vocab_size: int,
        d_model: int = 192,
        n_heads: int = 6,
        n_layers: int = 4,
        d_ff: int = 512,
        max_len: int = 128,
        pad_id: int = 0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.pad_id = pad_id
        self.tok_emb = nn.Embedding(vocab_size, d_model)
        self.pos_emb = nn.Embedding(max_len, d_model)
        self.blocks = [
            CausalBlock(d_model=d_model, n_heads=n_heads, d_ff=d_ff, dropout=dropout)
            for _ in range(n_layers)
        ]
        self.norm_f = nn.RMSNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def __call__(self, tokens: mx.array) -> mx.array:
        seq_len = tokens.shape[1]
        pos = mx.arange(seq_len)
        x = self.tok_emb(tokens) + self.pos_emb(pos)
        mask = nn.MultiHeadAttention.create_additive_causal_mask(seq_len)
        mask = mask.astype(x.dtype)
        for blk in self.blocks:
            x = blk(x, mask=mask)
        x = self.norm_f(x)
        return self.lm_head(x)

    def sequence_nll(self, tokens: mx.array) -> mx.array:
        """Return total NLL per sequence, shape (B,)."""
        inp = tokens[:, :-1]
        tgt = tokens[:, 1:]
        logits = self(inp)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        mask = (tgt != self.pad_id).astype(mx.float32)
        return mx.sum(ce * mask, axis=-1)

    def sample(
        self,
        batch_size: int,
        tokenizer: SelfiesTokenizer,
        max_new_tokens: int = 120,
        temperature: float = 0.95,
    ) -> mx.array:
        """Autoregressively sample token sequences ending with EOS/PAD."""
        self.eval()
        cur = mx.full((batch_size, 1), tokenizer.bos_id, dtype=mx.int32)
        finished = np.zeros(batch_size, dtype=bool)
        for _ in range(min(max_new_tokens, self.max_len - 1)):
            logits = self(cur)[:, -1, :] / max(1e-5, temperature)
            next_tok = mx.random.categorical(logits).astype(mx.int32)
            mx.eval(next_tok)
            nt_np = np.array(next_tok, dtype=np.int32)
            nt_np[finished] = tokenizer.pad_id
            finished |= nt_np == tokenizer.eos_id
            cur = mx.concatenate(
                [cur, mx.array(nt_np[:, None], dtype=mx.int32)], axis=1
            )
            if finished.all():
                break
        return cur


def _pad_batch(seqs: list[list[int]], pad_id: int) -> mx.array:
    max_l = max(len(s) for s in seqs)
    arr = np.full((len(seqs), max_l), pad_id, dtype=np.int32)
    for i, s in enumerate(seqs):
        arr[i, : len(s)] = s
    return mx.array(arr, dtype=mx.int32)


def _augment_smiles(
    smiles_list: list[str], n_random: int, rng: random.Random
) -> list[str]:
    out = list(smiles_list)
    for smi in smiles_list:
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        for _ in range(n_random):
            try:
                out.append(Chem.MolToSmiles(mol, doRandom=True, isomericSmiles=False))
            except Exception:  # noqa: BLE001
                continue
    rng.shuffle(out)
    return out


def _pretrain_prior(
    prior: SmilesGPT,
    tokenizer: SelfiesTokenizer,
    prior_smiles: list[str],
    corpus_smiles_set: set[str],
    epochs: int,
    batch_size: int,
    lr: float,
    seed: int,
    console: Console,
) -> tuple[float, float, float]:
    rng = random.Random(seed)
    optimizer = optim.AdamW(learning_rate=lr, weight_decay=1e-2)

    def loss_fn(model: SmilesGPT, batch: mx.array) -> mx.array:
        inp = batch[:, :-1]
        tgt = batch[:, 1:]
        logits = model(inp)
        ce = nn.losses.cross_entropy(logits, tgt, reduction="none")
        mask = (tgt != model.pad_id).astype(mx.float32)
        return mx.sum(ce * mask) / mx.maximum(mx.sum(mask), 1.0)

    # Pre-encode canonical SELFIES once for fast convergence and zero augmentation overhead
    encoded = [
        e
        for s in prior_smiles
        if (e := tokenizer.encode_smiles(s, max_len=prior.max_len)) is not None
    ]
    loss_and_grad = nn.value_and_grad(prior, loss_fn)
    total_steps = epochs * max(1, len(encoded) // batch_size)
    step = 0

    prior.train()
    for epoch in range(1, epochs + 1):
        rng.shuffle(encoded)
        epoch_losses: list[float] = []
        for i in range(0, len(encoded) - batch_size + 1, batch_size):
            # Cosine decay down to 10% of initial LR
            progress = min(1.0, step / max(1, total_steps))
            cur_lr = lr * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress)))
            optimizer.learning_rate = cur_lr
            batch = _pad_batch(encoded[i : i + batch_size], tokenizer.pad_id)
            loss, grads = loss_and_grad(prior, batch)
            grads, _ = optim.clip_grad_norm(grads, 1.0)
            optimizer.update(prior, grads)
            mx.eval(prior.parameters(), optimizer.state, loss)
            epoch_losses.append(float(loss))
            step += 1
        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            mean_l = sum(epoch_losses) / max(1, len(epoch_losses))
            console.print(
                f"    [Prior] Epoch {epoch:02d}/{epochs} | loss={mean_l:.4f} | lr={cur_lr:.2e}"
            )

    # Check sampled SELFIES -> RDKit validity, hard-medchem-filter pass, and novelty
    samples = prior.sample(batch_size=96, tokenizer=tokenizer, temperature=0.90)
    samples_np = np.array(samples, dtype=np.int32)
    valid = 0
    hard_pass = 0
    novel_valid = 0
    for row in samples_np:
        smi = tokenizer.decode_to_smiles(row.tolist())
        if not smi:
            continue
        metrics = evaluate_medchem_admet(smi)
        if metrics is not None:
            valid += 1
            if metrics["passes_hard_filter"]:
                hard_pass += 1
            if metrics["smiles"] not in corpus_smiles_set:
                novel_valid += 1
    validity = valid / len(samples_np)
    hard_pass_rate = hard_pass / len(samples_np)
    novel_rate = novel_valid / max(1, valid)
    console.print(
        f"    [Prior] Sampled validity (96 mols): {validity * 100:.1f}% | "
        f"hard-filter pass: {hard_pass_rate * 100:.1f}% | "
        f"novel vs corpus: {novel_rate * 100:.1f}%"
    )
    return validity, hard_pass_rate, novel_rate


def _generate_polished_analogs(
    top_smiles: list[str],
    existing_smiles: set[str],
    known_fps: list[Any],
    max_analogs: int = 120,
    seed: int = 42,
) -> list[str]:
    """Generate single-point aromatic bioisosteres & BRICS recombinations of top RL leads."""
    rng = random.Random(seed)
    candidates: set[str] = set()
    substituents = ["F", "C", "OC", "Cl", "C#N"]

    # 1. Single-point aromatic H -> F/Me/OMe/Cl/CN decorations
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

    # 2. BRICS recombination among top leads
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

    # Filter strictly to alert-free novel drug-like candidates
    kept: list[str] = []
    cand_list = sorted(candidates)
    rng.shuffle(cand_list)
    for smi in cand_list:
        metrics = evaluate_medchem_admet(smi)
        if metrics is None or not metrics["passes_hard_filter"]:
            continue
        fp = compute_morgan_fp(Chem.MolFromSmiles(metrics["smiles"]))
        if max_tanimoto(fp, known_fps) < 0.70:
            kept.append(metrics["smiles"])
            if len(kept) >= max_analogs:
                break
    return kept


def run_mlx_smiles_rl(
    corpus_path: Path = DEFAULT_DE_NOVO_DIR / "corpus.json",
    output_dir: Path = DEFAULT_DE_NOVO_DIR,
    epochs: int = 24,
    rl_steps: int = 35,
    batch_size: int = 48,
    sigma: float = 60.0,
    seed: int = 42,
) -> dict[str, Any]:
    console = Console()
    mx.random.seed(seed)
    rng = random.Random(seed)
    output_dir.mkdir(parents=True, exist_ok=True)

    corpus = json.loads(corpus_path.read_text(encoding="utf-8"))
    prior_smiles: list[str] = list(corpus["prior_smiles"])
    known_smiles: list[str] = list(corpus["tgfbr1_known_smiles"])
    known_inchikeys: set[str] = set(corpus["tgfbr1_known_inchikeys"])

    # Focus Prior training on clean, alert-free, synthesizable molecules; upsample hard-filter passers 2x
    train_prior_smiles: list[str] = []
    corpus_smiles_set: set[str] = set()
    for smi in prior_smiles:
        m = evaluate_medchem_admet(smi)
        if m is None:
            continue
        corpus_smiles_set.add(m["smiles"])
        if (
            m["pains_count"] == 0
            and m["brenk_count"] == 0
            and 180.0 <= m["mw"] <= 520.0
            and m["sa_score"] <= 5.0
            and m["rot_bonds"] <= 8
        ):
            train_prior_smiles.append(m["smiles"])
            if m["passes_hard_filter"]:
                train_prior_smiles.append(m["smiles"])

    # Precompute Morgan fingerprints of all known TGFBR1 actives + A1L30
    known_fps = [
        compute_morgan_fp(m)
        for s in known_smiles
        if (m := Chem.MolFromSmiles(s)) is not None
    ]

    tokenizer = SelfiesTokenizer.from_smiles(train_prior_smiles)
    tokenizer_path = output_dir / "selfies_tokenizer.json"
    prior_weights_path = output_dir / "prior_weights.safetensors"
    agent_weights_path = output_dir / "agent_weights.safetensors"
    rl_log_path = output_dir / "rl_log.jsonl"
    candidates_path = output_dir / "rl_candidates.json"

    tokenizer.save(tokenizer_path)
    console.print(
        f"[bold cyan]Stage 1: Pretraining MLX SmilesGPT Prior (SELFIES, "
        f"vocab={len(tokenizer.vocab)}, train_prior={len(train_prior_smiles)} mols, "
        f"canonical)...[/bold cyan]"
    )
    prior = SmilesGPT(
        vocab_size=len(tokenizer.vocab),
        d_model=192,
        n_heads=6,
        n_layers=4,
        d_ff=512,
        max_len=128,
        pad_id=tokenizer.pad_id,
        dropout=0.05,
    )
    validity, hard_pass_rate, novel_rate = _pretrain_prior(
        prior=prior,
        tokenizer=tokenizer,
        prior_smiles=train_prior_smiles,
        corpus_smiles_set=corpus_smiles_set,
        epochs=epochs,
        batch_size=64,
        lr=3.5e-4,
        seed=seed,
        console=console,
    )
    if validity < 0.80:
        raise RuntimeError(
            f"Prior sampled validity too low ({validity * 100:.1f}% < 80%)"
        )
    if hard_pass_rate < 0.15:
        raise RuntimeError(
            f"Prior hard-filter pass rate too low ({hard_pass_rate * 100:.1f}% < 15%)"
        )
    if novel_rate < 0.30:
        raise RuntimeError(
            f"Prior novelty rate too low ({novel_rate * 100:.1f}% < 30%)"
        )
    prior.save_weights(str(prior_weights_path))

    # Stage 2: REINVENT4 DAP Reinforcement Learning
    console.print(
        f"\n[bold cyan]Stage 2: REINVENT4 DAP RL against TGFBR1 (9J9D) Vina "
        f"({rl_steps} steps, batch={batch_size}, sigma={sigma})...[/bold cyan]"
    )
    prior.eval()
    agent = SmilesGPT(
        vocab_size=len(tokenizer.vocab),
        d_model=192,
        n_heads=6,
        n_layers=4,
        d_ff=512,
        max_len=128,
        pad_id=tokenizer.pad_id,
        dropout=0.0,
    )
    agent.load_weights(str(prior_weights_path))
    agent.train()
    optimizer = optim.AdamW(learning_rate=5e-5, weight_decay=0.0)

    def dap_loss_fn(
        model: SmilesGPT, tokens: mx.array, target_ll: mx.array
    ) -> mx.array:
        agent_ll = -model.sequence_nll(tokens)
        return mx.mean((target_ll - agent_ll) ** 2)

    dap_loss_and_grad = nn.value_and_grad(agent, dap_loss_fn)

    vina_cache: dict[str, float | None] = {}
    metrics_cache: dict[str, dict[str, Any]] = {}
    archive: dict[str, dict[str, Any]] = {}
    scaffold_counts: dict[str, int] = defaultdict(int)
    replay_buffer: list[tuple[float, str, list[int]]] = []  # (reward, canon, token_ids)

    log_lines: list[str] = []
    t0 = time.time()

    for step in range(1, rl_steps + 1):
        sampled = agent.sample(
            batch_size=batch_size, tokenizer=tokenizer, temperature=1.0
        )
        sampled_np = np.array(sampled, dtype=np.int32)

        step_rows: list[tuple[list[int], str | None, dict[str, Any] | None, float]] = []
        to_dock: list[str] = []
        seen_to_dock: set[str] = set()

        for row in sampled_np:
            ids = row.tolist()
            raw_smi = tokenizer.decode_to_smiles(ids)
            if not raw_smi:
                step_rows.append((ids, None, None, 0.0))
                continue
            cleaned = clean_canonical_smiles(raw_smi)
            if cleaned is None:
                step_rows.append((ids, None, None, 0.0))
                continue
            canon, mol = cleaned
            if canon not in metrics_cache:
                m = evaluate_medchem_admet(canon)
                if m is None:
                    step_rows.append((ids, None, None, 0.0))
                    continue
                fp = compute_morgan_fp(mol)
                m["max_tanimoto_to_known"] = round(max_tanimoto(fp, known_fps), 4)
                m["exact_known_match"] = m["inchikey"] in known_inchikeys
                metrics_cache[canon] = m
            m = metrics_cache[canon]
            # Only dock molecules passing the hard medchem gate & novelty check (huge speedup!)
            need_dock = (
                m["passes_hard_filter"]
                and (m["max_tanimoto_to_known"] < 0.70)
                and (not m["exact_known_match"])
            )
            if need_dock and canon not in vina_cache and canon not in seen_to_dock:
                to_dock.append(canon)
                seen_to_dock.add(canon)
            step_rows.append((ids, canon, m, 0.0))

        # Parallel AutoDock Vina docking (exhaustiveness=4) for new valid drug-like SMILES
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

        # Score rewards + apply scaffold diversity cap
        train_seqs: list[list[int]] = []
        train_rewards: list[float] = []
        step_valid = 0
        step_docked_affs: list[float] = []
        step_seen_in_batch: set[str] = set()

        for ids, canon, m, _ in step_rows:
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
                aff = vina_cache.get(canon)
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
                            "source": "mlx_rl",
                            **breakdown,
                        }
                        scaffold_counts[scaf] += 1
                        if reward >= 0.45:
                            replay_buffer.append((reward, canon, ids))
                    # Diversity cap: damp reward inside RL if scaffold already over-represented
                    if scaffold_counts[scaf] > 4 and canon not in step_seen_in_batch:
                        reward *= 0.65
            # Penalize duplicate sampling within same batch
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

        tokens_mx = _pad_batch(train_seqs, tokenizer.pad_id)
        rewards_mx = mx.array(train_rewards, dtype=mx.float32)
        prior_ll = -prior.sequence_nll(tokens_mx)
        prior_ll = mx.stop_gradient(prior_ll)
        target_ll = prior_ll + sigma * rewards_mx

        loss, grads = dap_loss_and_grad(agent, tokens_mx, target_ll)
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

    # Stage 2.5: Local Bioisostere / BRICS Polish
    sorted_rl = sorted(
        archive.values(),
        key=lambda c: (-c["reward"], c["vina_rl_affinity_kcal"]),
    )
    console.print(
        f"\n[bold cyan]Stage 2.5: Bioisostere & BRICS polish around top {min(15, len(sorted_rl))} RL leads...[/bold cyan]"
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
        max_analogs=120,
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
            fp = compute_morgan_fp(Chem.MolFromSmiles(m["smiles"]))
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
    out_payload = {
        "prior_validity": round(validity, 4),
        "rl_steps": rl_steps,
        "batch_size": batch_size,
        "sigma": sigma,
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


def main() -> None:
    run_mlx_smiles_rl()


if __name__ == "__main__":
    main()
