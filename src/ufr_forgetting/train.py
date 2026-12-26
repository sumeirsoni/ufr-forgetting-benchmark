"""Train and resume paired Phase 1 and Phase 2 runs."""

import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from .data import make_splits, training_batches
from .metrics import evaluate, measure, probe_factor2
from .models import D_MLP, N_HEADS, SEQ_LEN, STRUCTURAL_METHODS, DualRuleTransformer
from .regularizers import METHODS, REGULARIZED, RepresentationLoss, anna_loss, batch_normalize, neighbor_count


DEFAULT_SEEDS = (0, 1, 2)
PHASE2_WEIGHT_DECAY = 0.03


def add_options(parser):
    parser.add_argument("--p", type=int, default=29)
    parser.add_argument("--target", choices=("mlp", "attn"), default="mlp")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--phase1-steps", type=int, default=3000)
    parser.add_argument("--weight-decay", type=float, default=1.0, help="Phase 1 AdamW decay for non-baselines")
    parser.add_argument("--lambda-reg", type=float, default=0.1)
    parser.add_argument("--lambda-mlp-anna", type=float, default=0.01)
    parser.add_argument("--lambda-sae", type=float, default=0.01)
    parser.add_argument("--lambda-l1", type=float, default=1e-4)
    parser.add_argument("--lambda-cov", type=float, default=1.0)
    parser.add_argument("--selectivity-threshold", type=float, default=0.05)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--head1_warmup", "--head1-warmup", type=int, default=0,
                        help="Head-only steps before trunk adaptation. Enables the clean Phase 2 and probe.")
    parser.add_argument("--phase2_wd", "--phase2-wd", type=float, default=PHASE2_WEIGHT_DECAY)
    parser.add_argument("--phase1-source", type=Path, help="Reuse completed non-SAE checkpoints from this directory")


def configure(args):
    if args.p < 12 or not 2 <= args.batch_size <= 12_000 or args.threads < 1:
        raise ValueError("Require p >= 12, 2 <= batch size <= 12000, and positive thread count")
    if args.phase1_steps < 1:
        raise ValueError("Phase 1 requires at least one step")
    if not 0 <= args.head1_warmup < (100 if args.smoke else 1000):
        raise ValueError("Head warmup must leave at least one joint adaptation step")
    if args.phase1_source is not None and (args.smoke or not args.head1_warmup):
        raise ValueError("--phase1-source requires a full clean Phase 2")
    coefficients = (args.weight_decay, args.phase2_wd, args.lambda_reg, args.lambda_mlp_anna,
                    args.lambda_cov, args.lambda_sae, args.lambda_l1)
    if (not all(math.isfinite(value) and value >= 0 for value in coefficients)
            or not 0 < args.selectivity_threshold <= 1):
        raise ValueError("Require finite nonnegative loss weights and selectivity threshold in (0, 1]")
    torch.set_num_threads(args.threads)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else (
            "mps" if torch.backends.mps.is_available() else "cpu")
    if args.output is None:
        name = "smoke" if args.smoke else "results"
        suffix = "_warmup" if args.head1_warmup else ""
        args.output = Path("checkpoints") / f"{name}_p{args.p}{suffix}" / ("attn" if args.target == "attn" else "")
    if args.phase1_source is not None and args.output.resolve() == args.phase1_source.resolve():
        raise ValueError("Use a separate output directory for results that reuse Phase 1")
    args.output.mkdir(parents=True, exist_ok=True)
    return torch.device(args.device)


def smoke_checks(device, p):
    train, test = make_splits(p)
    rows = torch.cat((train[0], test[0]))
    assert rows.unique(dim=0).size(0) == 16_000 and (rows[:, -1] == p).all()
    model = DualRuleTransformer(p).to(device)
    x = train[0][:7].to(device)
    logits1, logits2, acts = model(x)
    assert logits1.shape == logits2.shape == (7, p)
    assert [h.shape for h in acts.mlp_acts] == [(7, D_MLP)] * 2
    assert [h.shape for h in acts.attn_weights] == [(7, N_HEADS * SEQ_LEN)] * 2
    for a in acts.attn_weights:
        torch.testing.assert_close(a.reshape(7, N_HEADS, SEQ_LEN).sum(-1), torch.ones_like(a[:, :4]))
    embedded = model.embedding(x) + model.position
    first, _, _ = model.blocks[0](embedded)
    changed = embedded.clone()
    changed[:, -1] += torch.arange(changed.shape[-1], device=device)
    changed_first, _, _ = model.blocks[0](changed)
    torch.testing.assert_close(first[:, :-1], changed_first[:, :-1])
    final, _, _ = model.blocks[1](first)
    torch.testing.assert_close(acts.residual, final[:, -1], atol=2e-6, rtol=1e-5)
    for k in (511, 384, 32, 5):
        assert neighbor_count(k, 7) == min(k, 6)
        h = torch.randn(7, 10, device=device, requires_grad=True)
        z = F.normalize((h - h.mean(0)) / (h.std(0, correction=0) + 1e-6), dim=1)
        distances = (z[:, None] - z[None, :]).square().sum(-1)
        distances.fill_diagonal_(torch.inf)
        expected = distances.topk(min(k, 6), largest=False).values.mean()
        loss = anna_loss(h, k)
        torch.testing.assert_close(loss, expected, atol=1e-6, rtol=1e-5)
        assert torch.isfinite(torch.autograd.grad(loss, h)[0]).all()
    print("Smoke checks passed: splits, shapes, causal masking, neighbor clamping and gradients.", flush=True)


def write_json(path, data):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def save_checkpoint(path, payload):
    temporary = path.with_suffix(".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def smoke_sae(device):
    regularizer = RepresentationLoss("sae_topk", "mlp", 1.0).to(device)
    batch = [torch.randn(13, D_MLP, device=device, requires_grad=True) for _ in range(2)]
    optimizer = torch.optim.AdamW(regularizer.parameters())
    loss = regularizer(batch)
    loss.backward()
    assert all(h.grad.isfinite().all() and h.grad.abs().sum() > 0 for h in batch)
    optimizer.step()
    regularizer.after_step()
    for autoencoder, h in zip(regularizer.autoencoders, batch):
        codes = autoencoder.encode(batch_normalize(h))
        assert codes.shape == (len(h), 1024) and (codes.count_nonzero(dim=1) == 32).all()
        norms = autoencoder.decoder.weight.norm(dim=0)
        torch.testing.assert_close(norms, torch.ones_like(norms))
    print("SAE smoke checks passed: 32 active latents, unit decoder columns, and finite input gradients.", flush=True)


def run_phase(args, method, seed, model, regularizer, train, test, directory,
              signature, active, shifted):
    phase = "phase2_reg_on" if active and shifted else "phase2_reg_off" if shifted else "phase1"
    checkpoint = directory / f"{phase}.pt"
    result_path = directory / f"{phase}.json"
    rate = 5e-4 if shifted else 1e-3
    max_steps = (100 if args.smoke else 1000) if shifted else (200 if args.smoke else args.phase1_steps)
    interval = 25 if shifted else 100
    warmup_steps = args.head1_warmup if shifted else 0
    decay = args.phase2_wd if shifted else args.weight_decay
    if method == "sgd_baseline":
        decay = 0
    reg_weight = args.lambda_reg
    if method == "sae_topk":
        reg_weight = args.lambda_sae
    elif args.target == "mlp" and method in ("anna", "anna_cov"):
        reg_weight = args.lambda_mlp_anna
    l1_weights = tuple(model.trunk_linear_weights()) if method == "l1_sparse" and not shifted else ()
    if l1_weights:
        reg_weight = args.lambda_l1
    isolated_parameters = tuple(model.factor2_trunk_parameters()) if shifted and method == "full_factored" else ()
    isolated_start = [p.detach().clone() for p in isolated_parameters]

    def stage_optimizer(head_only):
        for parameter in model.trunk_parameters():
            parameter.requires_grad_(not head_only)
        parameters = [p for p in model.parameters() if p.requires_grad]
        if active:
            parameters.extend(regularizer.parameters())
        optimizer = torch.optim.AdamW(parameters, lr=1e-3 if head_only else rate,
                                      weight_decay=0 if head_only else decay)
        if isolated_parameters and not head_only:
            optimized = {id(p) for group in optimizer.param_groups for p in group["params"]}
            assert all(id(p) in optimized and p.requires_grad for p in model.trunk_parameters())
        return parameters, optimizer

    step, streak, grok_step = 0, 0, None
    history = []
    state = None
    isolated_max = torch.zeros((), device=test[0].device)
    isolated_checks = 0
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if state["signature"] != signature:
            raise ValueError(f"Configuration changed for {checkpoint}; use a different --output")
        model.load_state_dict(state["model"])
        regularizer.load_state_dict(state["regularizer"])
        step, streak, grok_step, history = (state[key] for key in ("step", "streak", "grok_step", "history"))
        if isolated_parameters:
            isolated_max.fill_(state["factor2_max_abs_grad"])
            isolated_checks = state["factor2_gradient_checks"]
        if result_path.exists():
            if step < max_steps and streak != 3:
                raise ValueError(f"Result exists for an unfinished checkpoint: {checkpoint}")
            return json.loads(result_path.read_text())
    elif result_path.exists():
        raise FileNotFoundError(f"Missing checkpoint for {result_path}")
    # The checkpoint at the boundary still contains the head-only optimizer state.
    head_only = bool(warmup_steps and step <= warmup_steps)
    parameters, optimizer = stage_optimizer(head_only)
    if state is not None:
        optimizer.load_state_dict(state["optimizer"])
    frozen_trunk = [p.detach().clone() for p in model.trunk_parameters()] if head_only else []
    if shifted and step == 0:
        accuracy, _ = evaluate(model, test, args.batch_size, shifted, include_loss=bool(warmup_steps))
        history.append({"step": 0, **accuracy})
    frozen_head = [p.detach().clone() for p in model.head2.parameters()] if shifted else []
    stream = training_batches(train, args.batch_size, 10_000 + 2 * seed + shifted, step)
    started = time.monotonic()
    for step in range(step + 1, max_steps + 1) if streak != 3 else ():
        if warmup_steps and step == warmup_steps + 1:
            parameters, optimizer = stage_optimizer(head_only=False)
        model.train()
        x, y = next(stream)
        optimizer.zero_grad(set_to_none=True)
        if shifted:
            acts = model.encode(x)
            logits1 = model.shifted_logits(acts)
            task_loss = F.cross_entropy(logits1, y[:, 2])
        else:
            logits1, logits2, acts = model(x)
            task_loss = F.cross_entropy(logits1, y[:, 0]) + F.cross_entropy(logits2, y[:, 1])
        if l1_weights:
            reg_loss = torch.cat([weight.flatten() for weight in l1_weights]).abs().sum()
        else:
            reg_loss = regularizer(acts.for_target(args.target)) if active else task_loss.new_zeros(())
        loss = task_loss + reg_weight * reg_loss
        loss.backward()
        if isolated_parameters and step > warmup_steps:
            gradients = torch.cat([p.grad.detach().reshape(-1) for p in isolated_parameters])
            isolated_max = torch.maximum(isolated_max, gradients.abs().amax())
            isolated_checks += 1
        optimizer.step()
        if active:
            regularizer.after_step()
        if step == warmup_steps:
            for original, current in zip(frozen_trunk, model.trunk_parameters()):
                assert current.grad is None and torch.equal(original, current), "Warmup changed the trunk"
        if step % interval == 0 or step in (max_steps, warmup_steps):
            logged_loss, logged_reg = loss.item(), reg_loss.item()
            if not math.isfinite(logged_loss) or not all(p.isfinite().all().item() for p in parameters):
                raise FloatingPointError(f"Non-finite training state in {method} {phase} at step {step}")
            isolation = {}
            if isolated_parameters:
                isolation = {"factor2_max_abs_grad": isolated_max.item(), "factor2_gradient_checks": isolated_checks}
                assert isolation["factor2_max_abs_grad"] == 0, "Factor 2 received a gradient"
            accuracy, _ = evaluate(model, test, args.batch_size, shifted, include_loss=bool(warmup_steps))
            history.append({"step": step, "loss": logged_loss, "reg_loss": logged_reg, **accuracy})
            if not shifted:
                streak = streak + 1 if min(accuracy.values()) >= 0.98 else 0
                if streak == 3:
                    grok_step = history[-3]["step"]
            print(f"{args.target} {method} seed={seed} {phase} {step:4d} "
                  f"z1={accuracy['acc_z1']:.4f} z2={accuracy['acc_z2']:.4f} "
                  f"elapsed={time.monotonic() - started:.1f}s", flush=True)
            if step % 100 == 0 or step in (max_steps, warmup_steps) or streak == 3:
                save_checkpoint(checkpoint, {
                    "signature": signature, "step": step, "streak": streak, "grok_step": grok_step,
                    "history": history, "model": model.state_dict(),
                    "regularizer": regularizer.state_dict(), "optimizer": optimizer.state_dict(),
                    **isolation,
                })
            if streak == 3:
                break

    if shifted:
        for original, current in zip(frozen_head, model.head2.parameters()):
            assert current.grad is None and torch.equal(original, current), "Phase 2 changed head2"
    if isolated_parameters:
        assert isolated_checks == max_steps - warmup_steps and isolated_max.item() == 0
        assert all(torch.equal(before, after) for before, after in zip(isolated_start, isolated_parameters))
        print(f"Factor 2 trunk is bitwise unchanged with zero gradients at all {isolated_checks} "
              "trunk-adaptation steps.", flush=True)
    metrics, units = measure(model, test, args.batch_size, shifted, args.p, args.selectivity_threshold)
    if isolated_parameters:
        metrics.update(factor2_max_abs_grad=isolated_max.item(), factor2_gradient_checks=isolated_checks)
    if method == "full_factored" and not shifted:
        assert abs(metrics["gradient_cosine"]) < 1e-6, "Phase 1 gradients are not orthogonal"
    if l1_weights:
        with torch.no_grad():
            weights = torch.cat([weight.flatten() for weight in l1_weights])
            metrics["near_zero_trunk_weight_fraction"] = (weights.abs() < 1e-3).float().mean().item()
        print(f"Phase 1 near-zero trunk linear weights: {metrics['near_zero_trunk_weight_fraction']:.2%}", flush=True)
    if warmup_steps:
        metrics.update(probe_factor2(model, train, test, args.batch_size, args.p, seed))
        print(f"Phase 2 endpoint: frozen-head z2={metrics['acc_z2']:.4f}, "
              f"probe z2={metrics['probe_acc_z2']:.4f}", flush=True)
    if not shifted:
        train_accuracy, _ = evaluate(model, train, args.batch_size, shifted=False)
        metrics.update({f"train_{key}": value for key, value in train_accuracy.items()})
        print(f"Phase 1 endpoint: train z1={train_accuracy['acc_z1']:.4f}, "
              f"train z2={train_accuracy['acc_z2']:.4f}, test z1={metrics['acc_z1']:.4f}, "
              f"test z2={metrics['acc_z2']:.4f}, Layer 0 RankMe={metrics['rank_mlp0']:.2f}", flush=True)
    result = {"steps": step, "grok_step": grok_step, "history": history, "metrics": metrics, "units": units}
    write_json(result_path, result)
    return result


def run_condition(args, method, seed, device, phase1_only=False):
    if method in STRUCTURAL_METHODS:
        if args.phase1_source is not None:
            raise ValueError("The structural conditions require newly trained Phase 1 checkpoints")
        if not phase1_only and (not args.head1_warmup or args.phase2_wd != 0):
            raise ValueError("Use a positive --head1_warmup and --phase2_wd 0 for structural conditions")
    directory = args.output / method / f"seed_{seed}"
    directory.mkdir(parents=True, exist_ok=True)
    phase1_keys = ("p", "target", "smoke", "device", "threads", "batch_size",
                   "phase1_steps", "weight_decay", "lambda_reg", "lambda_mlp_anna",
                   "lambda_cov", "selectivity_threshold")
    signature = {"protocol": 2, "torch": str(torch.__version__), "method": method, "seed": seed,
                 **{key: getattr(args, key) for key in phase1_keys}}
    if method == "sae_topk":
        signature["lambda_sae"] = args.lambda_sae
    if method == "l1_sparse":
        signature["lambda_l1"] = args.lambda_l1
    torch.manual_seed(seed)
    model = DualRuleTransformer(args.p, method=method).to(device)
    regularizer = RepresentationLoss(method, args.target, args.lambda_cov).to(device)
    train, test = [tuple(t.to(device) for t in s) for s in make_splits(args.p)]
    phase1_directory = directory
    if args.phase1_source is not None and method != "sae_topk":
        phase1_directory = args.phase1_source / method / f"seed_{seed}"
        phase1 = json.loads((phase1_directory / "phase1.json").read_text())
    else:
        phase1 = run_phase(args, method, seed, model, regularizer, train, test, directory,
                           signature, method in REGULARIZED, shifted=False)
    variants = {}
    if phase1_only:
        return phase1, variants
    phase1_checkpoint = phase1_directory / "phase1.pt"
    state = torch.load(phase1_checkpoint, map_location="cpu", weights_only=True)
    if phase1_directory != directory:
        for key in ("protocol", "method", "seed", "p", "target", "batch_size", "phase1_steps",
                    "smoke", "weight_decay", "lambda_reg", "lambda_mlp_anna", "lambda_cov"):
            if state["signature"][key] != signature[key]:
                raise ValueError(f"Phase 1 mismatch for {key} in {phase1_checkpoint}")
        if (state["step"] != phase1["steps"] or state["grok_step"] != phase1["grok_step"]
                or state["history"] != phase1["history"]
                or (state["streak"] != 3 and state["step"] != args.phase1_steps)):
            raise ValueError(f"Inconsistent or unfinished Phase 1 at {phase1_checkpoint}")
    phase2_signature = {**signature, "phase2_weight_decay": args.phase2_wd}
    if args.head1_warmup:
        with phase1_checkpoint.open("rb") as file:
            phase2_signature.update(head1_warmup=args.head1_warmup,
                                    phase1_sha256=hashlib.file_digest(file, "sha256").hexdigest())
    branches = (False, True) if method in REGULARIZED and not args.head1_warmup else (False,)
    for active in branches:
        model.load_state_dict(state["model"])
        regularizer.load_state_dict(state["regularizer"])
        model.head2.requires_grad_(False)
        model.zero_grad(set_to_none=True)
        variants[active] = run_phase(args, method, seed, model, regularizer, train, test,
                                     directory, phase2_signature, active, shifted=True)
    return phase1, variants


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_options(parser)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--phase1-only", action="store_true")
    args = parser.parse_args()
    if args.method == "sae_topk" and args.target != "mlp":
        parser.error("sae_topk requires --target mlp")
    device = configure(args)
    if args.smoke:
        smoke_checks(device, args.p)
        if args.method == "sae_topk":
            smoke_sae(device)
    run_condition(args, args.method, args.seed, device, phase1_only=args.phase1_only)


if __name__ == "__main__":
    main()
