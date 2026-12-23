import math
import os
import shutil
import subprocess
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
import torch

from susie_torch import FitError, fit, fit_batch
from susie_torch.cli import main
from susie_torch.fit import adjust_z

ROOT = Path(__file__).resolve().parents[1]
TOL = 1e-6


def region(seed, p=120, n=5000, causal=2):
    """A block-correlated LD matrix in float64 and Z-scores drawn from it."""
    rng = np.random.default_rng(seed)
    latent = rng.standard_normal((800, p // 10))
    load = rng.uniform(0.4, 0.95, p)
    G = latent[:, np.arange(p) // 10] * load + rng.standard_normal((800, p)) * np.sqrt(1 - load ** 2)
    G = (G - G.mean(0)) / G.std(0)
    R = G.T @ G / 800
    np.fill_diagonal(R, 1.0)
    beta = np.zeros(p)
    beta[rng.choice(p, causal, replace=False)] = rng.uniform(5, 9, causal) / math.sqrt(n)
    return math.sqrt(n) * R @ beta + G.T @ rng.standard_normal(800) / math.sqrt(800), R


@pytest.fixture(scope="module")
def batch():
    z, R = region(3)
    rng = np.random.default_rng(4)
    Z = np.stack([z, region(5)[0], -z, z * 0.3], axis=1)
    mask = np.ones(Z.shape, dtype=bool)
    mask[rng.choice(z.size, 30, replace=False), 1] = False
    mask[rng.choice(z.size, 60, replace=False), 3] = False
    weights = rng.gamma(1.0, 1.0, z.size)
    settings = {"n": np.array([5000, 3000, 8000, 5000.0]), "L": np.array([10, 4, 10, 6]),
                "estimate_residual_variance": np.array([False, True, False, True]),
                "prior_weights": [None, weights, None, weights], "mask": mask}
    return Z, R, settings, fit_batch(Z, R, **settings)


def test_each_column_matches_its_own_fit_on_its_variants(batch):
    Z, R, settings, out = batch
    for g in range(Z.shape[1]):
        idx = np.flatnonzero(settings["mask"][:, g])
        prior = settings["prior_weights"][g]
        one = fit(Z[idx, g], R[np.ix_(idx, idx)], settings["n"][g], L=int(settings["L"][g]),
                  prior_weights=None if prior is None else prior[idx],
                  estimate_residual_variance=bool(settings["estimate_residual_variance"][g]))
        assert np.abs(out.pip[idx, g] - one.pip).max() <= TOL
        assert np.isnan(out.pip[~settings["mask"][:, g], g]).all()
        assert [s.tolist() for s in out.sets[g]] == [idx[s].tolist() for s in one.sets]
        assert out.converged[g] == one.converged
        assert abs(out.s[g] - one.s) <= TOL


def test_one_column_batch_is_fit(batch):
    Z, R, _, _ = batch
    one, col = fit(Z[:, 0], R, 5000), fit_batch(Z[:, :1], R, 5000)
    assert np.array_equal(one.pip, col.pip[:, 0]) and one.s == col.s[0]


def test_masked_variants_never_enter_a_set(batch):
    _, _, settings, out = batch
    assert np.isnan(out.cs[~settings["mask"]]).all()


def test_errors_stop_only_their_own_column():
    z, R = region(6)
    weights = np.ones(z.size)
    weights[:] = 0
    out = fit_batch(np.stack([z, z, z], 1), R, np.array([5000, 1, 5000.0]), prior_weights=[None, None, weights])
    assert out.error == [None, "n must be greater than 1",
                         "Prior weight should greater than 0 for at least one variable."]
    assert np.isnan(out.pip[:, 1:]).all() and not np.isnan(out.pip[:, 0]).any()


def test_fit_raises_where_susier_stops_and_keeps_s():
    z, R = region(6)
    with pytest.raises(FitError, match="Prior weight") as e:
        fit(z, R, 5000, prior_weights=np.zeros(z.size))
    assert e.value.s is not None
    with pytest.raises(FitError, match="greater than 1") as e:
        fit(z, R, 1)
    assert e.value.s is None


def test_missing_z_counts_as_zero():
    z, R = region(6)
    gap = z.copy()
    gap[[4, 9]] = np.nan
    a, b = fit(gap, R, 5000), fit(np.nan_to_num(gap), R, 5000)
    assert a.s == b.s and np.array_equal(a.pip, b.pip)


def test_infinite_z_counts_as_zero_in_the_fit_and_spoils_s():
    z, R = region(6)
    wild = z.copy()
    wild[4] = np.inf
    with pytest.warns(UserWarning, match="infinite"):
        a = fit(wild, R, 5000)
    wild[4] = 0.0
    assert np.array_equal(a.pip, fit(wild, R, 5000).pip) and a.s > 0.99


def test_asymmetric_r_is_made_symmetric_with_a_warning():
    z, R = region(6)
    lopsided = R + np.triu(np.random.default_rng(0).normal(0, 0.01, R.shape), 1)
    before = lopsided.copy()
    with pytest.warns(UserWarning, match="not symmetric"):
        a = fit(z, lopsided, 5000)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        b = fit(z, (lopsided + lopsided.T) / 2, 5000)
    assert np.array_equal(a.pip, b.pip) and a.s == b.s and np.array_equal(lopsided, before)


def test_a_diagonal_that_is_not_one_warns():
    z, R = region(6)
    with pytest.warns(UserWarning, match="diagonal"):
        fit(z, R * 1.5, 5000, check_ld=False)


def test_r_may_be_read_only_reversed_or_float32():
    z, R = region(6)
    frozen = R.copy()
    frozen.setflags(write=False)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        a, b = fit(z, frozen, 5000), fit(z[::-1], R[::-1, ::-1], 5000)
        c = fit(z, R.astype(np.float32), 5000, dtype="float32")
    assert np.array_equal(a.pip, fit(z, R, 5000).pip) and np.allclose(a.pip, b.pip[::-1], atol=1e-8)
    assert np.allclose(a.pip, c.pip, atol=1e-3)


@pytest.mark.parametrize("change, message", [
    (dict(prior_weights=-np.ones(120)), "prior_weights must not be negative"),
    (dict(dtype=torch.float16), "dtype must be float64 or float32"),
    (dict(dtype="int32"), "dtype must be float64 or float32"),
    (dict(coverage=95), "coverage"), (dict(coverage=math.nan), "coverage"),
    (dict(L=0), "L must be at least 1"), (dict(n=math.nan), "n must be a finite number"),
    (dict(n=None), "n must be a finite number"), (dict(max_iter=0), "max_iter"),
    (dict(scaled_prior_variance=-1), "scaled_prior_variance"),
    (dict(scaled_prior_variance=50), "scaled_prior_variance"),
    (dict(estimate_residual_variance="FALSE"), "estimate_residual_variance must be True or False"),
    (dict(check_ld="no"), "check_ld must be True or False"),
])
def test_invalid_arguments_say_what_is_wrong(change, message):
    z, R = region(6)
    with pytest.raises(ValueError, match=message):
        fit(z, R, **{"n": 5000, **change})


def test_other_invalid_inputs():
    z, R = region(6)
    with pytest.raises(TypeError, match="R must be a dense matrix"):
        fit(z, np.array([["a"]]), 5000)
    with pytest.raises(ValueError, match="at least one Z-score"):
        fit_batch(np.empty((120, 0)), R, 5000)
    assert np.array_equal(fit(z, R, 5000, L=10.0).pip, fit(z, R, 5000).pip)
    assert np.array_equal(fit(z, R, 5000, dtype=np.float32).pip, fit(z, R, 5000, dtype=torch.float32).pip)
    nothing = fit_batch(np.stack([z, z], 1), R, 5000, mask=np.stack([np.ones(120, bool), np.zeros(120, bool)], 1))
    assert nothing.error[1] == "The column has no variants" and np.isnan(nothing.s[1]) and nothing.error[0] is None
    weights = np.ones(120)
    weights[3] = np.inf
    with pytest.raises(FitError, match="missing value"):
        fit(z, R, 5000, prior_weights=weights)


def test_imports_without_the_resource_module():
    code = "import sys; sys.modules['resource'] = None; import susie_torch.stages as s; print(s.host_peak_gib() > 0)"
    assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout


def test_cli_reports_bad_files_in_one_line(tmp_path, capsys):
    z, R = region(10, p=60)
    np.savetxt(tmp_path / "z.txt", z)
    R.tofile(tmp_path / "ld.f64")
    args = [str(tmp_path / "z.txt"), str(tmp_path / "ld.f64"), "5000", "10", "0.95", str(tmp_path / "out"), "none",
            "FALSE", "TRUE"]
    assert main(args) == 2 and "28,800 bytes" in capsys.readouterr().err
    assert main([str(tmp_path / "absent.txt"), *args[1:]]) == 2 and "absent.txt" in capsys.readouterr().err
    (tmp_path / "z.txt").write_text("z\n1.0\n")
    assert main(args) == 2 and "numbers only" in capsys.readouterr().err
    assert not any(tmp_path.glob("out*"))
    with pytest.raises(SystemExit):
        main(["--version"])
    assert "susie-torch 0." in capsys.readouterr().out


def test_xcorr_changes_only_the_last_bit_of_purity(batch):
    Z, R, settings, out = batch
    other = fit_batch(Z, R, **settings, xcorr="unscaled")
    assert np.array_equal(out.pip, other.pip, equal_nan=True)
    assert all(np.allclose(a, b, atol=1e-12) for a, b in zip(out.purity, other.purity))
    with pytest.raises(ValueError, match="xcorr"):
        fit_batch(Z, R, **settings, xcorr="R")


def test_missing_ld_values_inside_and_outside_a_column():
    z, R = region(7, p=40)
    R = R.copy()
    R[3, 5] = R[5, 3] = np.nan
    mask = np.ones((40, 2), dtype=bool)
    mask[3, 1] = False
    out = fit_batch(np.stack([z, z], 1), R, 5000, mask=mask, check_ld=False)
    assert out.error[0] == "Input XtX matrix contains NAs"
    assert out.error[1].startswith("R has missing values")
    checked = fit_batch(np.stack([z, z], 1), R, 5000, mask=mask)
    assert checked.error[0] == "infinite or missing values in 'x'" and np.isnan(checked.s[0])
    assert checked.error[1].startswith("R has missing values") and np.isfinite(checked.s[1])
    with pytest.raises(FitError, match="missing values in 'x'") as e:
        fit(z, R, 5000)
    assert e.value.s is None


def test_approx_ld_check_is_exact_on_positive_definite_ld(batch):
    Z, R, settings, out = batch
    approx = fit_batch(Z, R, **settings, ld_check_mode="approx")
    full = settings["mask"].all(0)
    assert np.array_equal(approx.s[full], out.s[full])
    assert np.abs(approx.s - out.s).max() <= TOL
    assert np.array_equal(approx.pip, out.pip, equal_nan=True)


def test_approx_ld_check_uses_the_full_matrix_projection():
    from susie_torch.brent import fmin_batch
    from susie_torch.ldcheck import eigen

    z, R = region(12, p=80)
    rng = np.random.default_rng(13)
    noise = rng.standard_normal(R.shape) * 0.05
    R = R + (noise + noise.T) / 2
    np.fill_diagonal(R, 1.0)
    keep = np.ones(80, dtype=bool)
    keep[rng.choice(80, 12, replace=False)] = False
    lam, vec = eigen(torch.as_tensor(R))
    A = ((vec * lam) @ vec.T).numpy()[np.ix_(keep, keep)]
    zo = adjust_z(z, 5000)[keep]

    def nll(s, idx):
        S = [(1 - x) * A + x * np.eye(A.shape[0]) for x in s]
        return np.array([0.5 * np.linalg.slogdet(m)[1] + 0.5 * zo @ np.linalg.solve(m, zo) for m in S])

    out = fit_batch(z, R, 5000, mask=keep, ld_check_mode="approx")
    assert abs(out.s[0] - fmin_batch(nll, 0.0, 1.0, 1)[0]) <= TOL
    assert abs(out.s[0] - fit_batch(z, R, 5000, mask=keep).s[0]) > 1e-3


def test_approx_ld_check_falls_back_to_exact_when_ld_has_nan():
    z, R = region(7, p=40)
    R = R.copy()
    R[3, 5] = R[5, 3] = np.nan
    mask = np.ones((40, 2), dtype=bool)
    mask[[3, 9], 1] = False
    exact = fit_batch(np.stack([z, z], 1), R, 5000, mask=mask)
    approx = fit_batch(np.stack([z, z], 1), R, 5000, mask=mask, ld_check_mode="approx")
    assert approx.s[1] == exact.s[1] and np.isfinite(exact.s[1])
    with pytest.raises(ValueError, match="ld_check_mode"):
        fit_batch(z, R, 5000, ld_check_mode="schur")


def test_susier_014_differs_only_through_the_prior():
    z, R = region(8)
    plain = fit_batch(z, R, 5000)
    new = fit_batch(z, R, 5000, susier="0.14.2")
    assert np.abs(plain.pip - new.pip).max() <= TOL
    weights = np.ones(z.size)
    weights[np.argmax(np.abs(z))] = 0
    old = fit_batch(z, R, 5000, prior_weights=weights)
    new = fit_batch(z, R, 5000, prior_weights=weights, susier="0.14.2")
    top = np.argmax(np.abs(z))
    assert old.alpha[:, top, 0].max() == 0 and new.alpha[:, top, 0].max() > 0


def test_float32_stays_close():
    z, R = region(9)
    a, b = fit(z, R, 5000), fit(z, R, 5000, dtype=torch.float32)
    assert np.abs(a.pip - b.pip).max() < 1e-3


def test_cli_writes_what_susie_rss_writes(tmp_path):
    z, R = region(10, p=60)
    np.savetxt(tmp_path / "z.txt", z)
    R.astype(np.float32).tofile(tmp_path / "ld.f32")
    prefix = tmp_path / "out"
    assert main([str(tmp_path / "z.txt"), str(tmp_path / "ld.f32"), "5000", "10", "0.95", str(prefix), "none",
                 "FALSE", "TRUE"]) == 0
    lines = Path(f"{prefix}.susie.tsv").read_text().splitlines()
    assert lines[0] == "pip\tcs\tconverged" and len(lines) == 61
    assert all(line.split("\t")[2] == "TRUE" for line in lines[1:])
    float(Path(f"{prefix}.susie.lambda.txt").read_text())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_gpu_matches_cpu(batch):
    Z, R, settings, out = batch
    gpu = fit_batch(Z, R, **settings, device="cuda")
    assert np.nanmax(np.abs(gpu.pip - out.pip)) <= TOL
    assert np.nanmax(np.abs(gpu.s - out.s)) <= TOL
    assert [[s.tolist() for s in c] for c in gpu.sets] == [[s.tolist() for s in c] for c in out.sets]


def rscript():
    path = os.environ.get("SUSIE_TORCH_RSCRIPT") or shutil.which("Rscript")
    if not path:
        return None, None
    run = subprocess.run([path, "-e", 'cat(as.character(packageVersion("susieR")))'], capture_output=True, text=True)
    return (path, run.stdout.strip()) if run.returncode == 0 else (None, None)


RSCRIPT, SUSIER = rscript()


@pytest.mark.skipif(SUSIER not in ("0.12.35", "0.14.2"), reason="needs Rscript with susieR 0.12.35 or 0.14.2")
@pytest.mark.parametrize("erv, check_ld", [("FALSE", "TRUE"), ("TRUE", "FALSE")])
def test_matches_susier(tmp_path, erv, check_ld):
    z, R = region(11, p=150, causal=3)
    np.savetxt(tmp_path / "z.txt", z)
    R.astype(np.float32).tofile(tmp_path / "ld.f32")
    args = [str(tmp_path / "z.txt"), str(tmp_path / "ld.f32"), "5000", "10", "0.95"]
    tail = ["none", erv, check_ld]
    subprocess.run([RSCRIPT, str(ROOT / "validation" / "susie_rss.R"), *args, str(tmp_path / "r"), *tail], check=True,
                   capture_output=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        assert main([*args, str(tmp_path / "t"), *tail, "--susier", SUSIER, "--device", "cpu",
                     "--scaled-prior-variance", "1e-4", "--xcorr", "unscaled"]) == 0
    r = [line.split("\t") for line in (tmp_path / "r.susie.tsv").read_text().splitlines()[1:]]
    t = [line.split("\t") for line in (tmp_path / "t.susie.tsv").read_text().splitlines()[1:]]
    assert max(abs(float(a[0]) - float(b[0])) for a, b in zip(r, t)) <= TOL
    assert [a[1:] for a in r] == [b[1:] for b in t]
    sr, st = ((tmp_path / f"{k}.susie.lambda.txt").read_text().strip() for k in "rt")
    assert sr == st or abs(float(sr) - float(st)) <= TOL


@pytest.mark.skipif(SUSIER != "0.12.35", reason="needs Rscript with susieR 0.12.35")
def test_lbf_matches_susier(tmp_path):
    z, R = region(11, p=150, causal=3)
    np.savetxt(tmp_path / "z.txt", z)
    np.savetxt(tmp_path / "R.txt", R)
    code = ('z <- scan("z.txt", quiet = TRUE); R <- matrix(scan("R.txt", quiet = TRUE), length(z)); n <- 5000; '
            "z <- z * sqrt((n - 1) / (z^2 + n - 2)); "
            "f <- susieR::susie_suff_stat(XtX = (n - 1) * R, Xty = sqrt(n - 1) * z, yty = n - 1, n = n, L = 10, "
            "scaled_prior_variance = 1e-4, estimate_residual_variance = FALSE, standardize = FALSE, "
            "check_prior = TRUE, coverage = NULL); "
            'cat(sprintf("%.17g", f$lbf), sep = "\\n")')
    out = subprocess.run([RSCRIPT, "-e", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    expected = np.array(out.stdout.split(), dtype=float)
    assert np.allclose(fit(z, R, 5000, scaled_prior_variance=1e-4, check_ld=False).lbf, expected, atol=1e-6)


@pytest.mark.skipif(SUSIER != "0.12.35", reason="needs Rscript with susieR 0.12.35")
def test_defaults_match_susie_rss(tmp_path):
    z, R = region(11, p=150, causal=3)
    np.savetxt(tmp_path / "z.txt", z)
    np.savetxt(tmp_path / "R.txt", R)
    code = ('z <- scan("z.txt", quiet = TRUE); R <- matrix(scan("R.txt", quiet = TRUE), length(z)); '
            "f <- susieR::susie_rss(z, R, n = 5000); cs <- rep(NA, length(z)); "
            "for (i in rev(seq_along(f$sets$cs))) cs[f$sets$cs[[i]]] <- i; "
            's <- susieR::estimate_s_rss(z, R, n = 5000); cat(sprintf("%.17g", c(s, f$pip, cs)), sep = "\\n")')
    out = subprocess.run([RSCRIPT, "-e", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    expected = np.array([math.nan if v == "NA" else float(v) for v in out.stdout.split()])
    ours = fit(z, R, 5000)
    assert abs(ours.s - expected[0]) <= TOL
    assert np.abs(ours.pip - expected[1:151]).max() <= TOL
    assert np.array_equal(ours.cs, expected[151:], equal_nan=True) and np.isfinite(ours.cs).any()


@pytest.mark.skipif(SUSIER != "0.12.35", reason="needs Rscript with susieR 0.12.35")
def test_asymmetric_r_matches_susie_rss(tmp_path):
    z, R = region(11, p=150, causal=3)
    R = R + np.triu(np.random.default_rng(1).normal(0, 0.01, R.shape), 1)
    np.savetxt(tmp_path / "z.txt", z)
    np.savetxt(tmp_path / "R.txt", R)
    code = ('z <- scan("z.txt", quiet = TRUE); R <- matrix(scan("R.txt", quiet = TRUE), length(z), byrow = TRUE); '
            'f <- susieR::susie_rss(z, R, n = 5000); cat(sprintf("%.17g", f$pip), sep = "\\n")')
    out = subprocess.run([RSCRIPT, "-e", code], cwd=tmp_path, capture_output=True, text=True, check=True)
    with pytest.warns(UserWarning, match="not symmetric"):
        ours = fit(z, R, 5000, check_ld=False)
    assert np.abs(ours.pip - np.array(out.stdout.split(), dtype=float)).max() <= TOL


@pytest.mark.skipif(SUSIER not in ("0.12.35", "0.14.2"), reason="needs Rscript with susieR 0.12.35 or 0.14.2")
def test_missing_ld_value_stops_as_susie_rss_does(tmp_path):
    z, R = region(7, p=40)
    R[3, 5] = R[5, 3] = np.nan
    np.savetxt(tmp_path / "z.txt", z)
    R.astype(np.float32).tofile(tmp_path / "ld.f32")
    args = [str(tmp_path / "z.txt"), str(tmp_path / "ld.f32"), "5000", "10", "0.95"]
    r = subprocess.run([RSCRIPT, str(ROOT / "validation" / "susie_rss.R"), *args, str(tmp_path / "r"), "none", "FALSE",
                        "TRUE"], capture_output=True, text=True)
    assert r.returncode == 1 and "infinite or missing values in 'x'" in r.stderr
    assert main([*args, str(tmp_path / "t"), "none", "FALSE", "TRUE", "--device", "cpu"]) == 1
    assert not any(tmp_path.glob("*.susie.lambda.txt"))
