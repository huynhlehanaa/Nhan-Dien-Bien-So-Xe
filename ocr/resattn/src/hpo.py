"""Dò siêu tham số (HPO) bằng Optuna trên val_sub (không bao giờ dùng test).

Quy trình:
    A. run_hpo(): n_trials lần thử, mỗi lần train trên train_sub (epochs_per_trial, seed cố định) → điểm trên val_sub.
       TPE (Bayesian) đề xuất bộ siêu tham số tiếp theo từ các lần trước; MedianPruner cắt sớm lần thử kém.
    B. best_config(): áp bộ tốt nhất vào config → huấn luyện cuối 3 seed × 120 epoch (train_one).
    C. Chấm test đóng băng 1 lần (evaluate_checkpoint). HPO KHÔNG BAO GIỜ nhìn thấy test.

Không gian tìm kiếm: config → hpo.space.
Mỗi khoá là đường dẫn "mục.tham_số" trong config, vd training.lr, model.dropout.
"""
import copy
import json
from pathlib import Path

from .train import train_one
from .utils import save_json


def get_space(cfg):
    return dict(cfg["hpo"]["space"])


def apply_params(cfg, params):
    """Trả về bản sao config đã gán các siêu tham số {"mục.khoá": giá_trị}."""
    out = copy.deepcopy(cfg)
    for path, v in params.items():
        sect, key = path.split(".", 1)
        if sect not in out:
            raise KeyError(f"Siêu tham số '{path}': config không có mục '{sect}'")
        out[sect][key] = v
    return out


def suggest(trial, space):
    params = {}
    for name, sp in space.items():
        t = sp["type"]
        if t == "float":
            params[name] = trial.suggest_float(name, sp["low"], sp["high"], log=sp.get("log", False))
        elif t == "int":
            params[name] = trial.suggest_int(name, sp["low"], sp["high"], log=sp.get("log", False))
        elif t == "categorical":
            params[name] = trial.suggest_categorical(name, sp["choices"])
        else:
            raise ValueError(f"Kiểu '{t}' không hỗ trợ cho {name}")
    return params


def objective_value(best):
    """Tối đa Strict EM trên val_sub; hoà thì CER thấp hơn thắng (hệ số nhỏ chỉ để phá hoà)."""
    return float(best["strict_em"]) - 1e-3 * float(best["cer"])


def _make_study(cfg, out_dir):
    import optuna
    hp = cfg["hpo"]
    sampler = optuna.samplers.TPESampler(seed=hp["seed"], n_startup_trials=hp["n_startup_trials"])
    pruner = optuna.pruners.MedianPruner(n_startup_trials=hp["pruner"]["n_startup_trials"],
                                         n_warmup_steps=hp["pruner"]["n_warmup_epochs"])
    storage = f"sqlite:///{(Path(out_dir) / 'study.db').resolve().as_posix()}"
    return optuna.create_study(study_name=cfg["experiment"]["name"], storage=storage, load_if_exists=True,
                               direction="maximize", sampler=sampler, pruner=pruner)


def run_hpo(cfg, ds_dir, out_dir, device=None, n_trials=None, epochs=None, workers=None, log=print,
            timeout=None):
    """Chạy (hoặc chạy tiếp) HPO. Kết quả trong out_dir: study.db, trials.csv, best_params.json, trial_XXX/results.csv."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    hp = cfg["hpo"]
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    study = _make_study(cfg, out_dir)
    space = get_space(cfg)
    target = n_trials or hp["n_trials"]
    done = [t for t in study.trials if t.state in (optuna.trial.TrialState.COMPLETE, optuna.trial.TrialState.PRUNED)]
    remaining = max(0, target - len(done))
    log(f"[HPO {cfg['experiment']['name']}] {len(space)} siêu tham số | {target} lần thử "
        f"({len(done)} đã xong, còn {remaining}) | {epochs or hp['epochs_per_trial']} epoch/lần thử")

    def objective(trial):
        params = suggest(trial, space)
        tcfg = apply_params(cfg, params)

        def report(ep, kpi, best):
            trial.report(objective_value(best), ep)        # điểm tốt nhất tới epoch này (không giảm)
            if trial.should_prune():
                raise optuna.TrialPruned()

        s = train_one(tcfg, hp["seed"], ds_dir, out_dir / f"trial_{trial.number:03d}", device,
                      epochs=epochs or hp["epochs_per_trial"], workers=workers, log=log,
                      epoch_callback=report, save_checkpoints=False, log_every=0)
        for k in ("strict_em", "nospace_em", "cer", "one_minus_ned"):
            trial.set_user_attr(k, float(s["best"][k]))
        trial.set_user_attr("best_epoch", int(s["best"]["epoch"]))
        return objective_value(s["best"])

    def on_done(study_, trial):
        short = {k.split(".")[-1]: (f"{v:.2e}" if isinstance(v, float) and v < 0.01 else
                                    f"{v:.4g}" if isinstance(v, float) else v) for k, v in trial.params.items()}
        val = f"{trial.value:.2f}" if trial.value is not None else "-"
        best = study_.best_value if any(t.state == optuna.trial.TrialState.COMPLETE for t in study_.trials) else float("nan")
        mins = trial.duration.total_seconds() / 60 if trial.duration else float("nan")
        log(f"  lần thử {trial.number:3d} [{trial.state.name:8s}] {mins:5.1f} phút | Strict EM {val:>6} | tốt nhất {best:.2f} | {short}")

    if remaining:
        study.optimize(objective, n_trials=remaining, timeout=timeout, callbacks=[on_done], gc_after_trial=True)
    export_study(study, out_dir)
    return study


def export_study(study, out_dir):
    import optuna
    out_dir = Path(out_dir)
    df = study.trials_dataframe(attrs=("number", "value", "state", "params", "user_attrs", "duration"))
    df.to_csv(out_dir / "trials.csv", index=False)
    complete = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if complete:
        b = study.best_trial
        save_json(dict(params=b.params, value=b.value, trial=b.number, **b.user_attrs,
                       n_complete=len(complete),
                       n_pruned=sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)),
                  out_dir / "best_params.json")
    return df


def best_config(cfg, hpo_dir):
    """Config cuối = config gốc + bộ siêu tham số tốt nhất trong hpo_dir/best_params.json."""
    best = json.loads((Path(hpo_dir) / "best_params.json").read_text(encoding="utf-8"))
    return apply_params(cfg, best["params"]), best
