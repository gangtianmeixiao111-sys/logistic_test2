"""Frozen binary model scorer. No training, external services or pickle."""
import math
from ctypes import c_float


def leaf(tree, x, strict=False, double=False):
    node = tree[0]
    while isinstance(node, list):
        index, threshold, left, right = node
        v = x[index] if double else c_float(x[index]).value
        go_left = v < threshold if strict else v <= threshold
        node = tree[left if go_left else right]
    return node


def sigmoid(z):
    if z >= 0:
        return 1 / (1 + math.exp(-z))
    e = math.exp(z)
    return e / (1 + e)


def score(model, x):
    kind = model["kind"]
    if kind in ("rf", "et", "dt", "bagging"):
        return sum(leaf(t, x) for t in model["trees"]) / len(model["trees"])
    if kind == "ada":
        votes = sum(w if leaf(tree, x) > .5 else -w
                    for tree, w in zip(model["trees"], model["weights"], strict=True))
        return sigmoid(model["factor"] * votes)
    if kind == "xgb":
        margin = 0.
        for tree in model["trees"]:
            margin = c_float(margin + leaf(tree, x, strict=True)).value
        return sigmoid(margin)
    if kind in ("soft_vote", "weighted_vote", "super_learner"):
        return max(0., min(1., sum(weight * score(base, x) for weight, base in
                                     zip(model["weights"], model["bases"], strict=True))))
    if kind in ("lgbm", "histgb"):
        margin = model["intercept"]
        for t in model["trees"]:
            margin += leaf(t, x, double=True)
        return sigmoid(margin)
    if kind == "catboost":
        margin = 0.
        for splits, values in model["trees"]:
            index = sum(1 << i for i, (j, border) in enumerate(splits)
                        if c_float(x[j]).value > border)
            margin += values[index]
        return sigmoid(model["intercept"] + model["multiplier"] * margin)
    if "center" in model:
        x = [(v-c)/s for v, c, s in zip(x, model["center"], model["scale"], strict=True)]
    if kind == "knn":
        distances = []
        for i, center in enumerate(model["centers"]):
            d = 0.
            for a, b in zip(center, x, strict=True):
                delta = a - b
                d += delta * delta
            distances.append((d, i))
        closest = sorted(distances)[:model["neighbours"]]
        return sum(model["rates"][i] for _, i in closest) / model["neighbours"]
    if kind == "qda":
        def loglik(k):
            d = [v - mu for v, mu in zip(x, model["mu"][k], strict=True)]
            z = 0.
            for i, a in enumerate(d):
                for j, b in enumerate(d):
                    z += a * model["precision"][k][i][j] * b
            return model["offset"][k] - .5 * z
        return sigmoid(loglik(1) - loglik(0))
    if kind == "gam":
        x = x.copy()
        for v, t in zip(x, model["knots"]):
            if not t:
                continue
            a, b = t[-2:]
            s = min(v, b)
            for k in t[:-2]:
                g = (max(s-k, 0.) ** 3 - max(s-a, 0.) ** 3 * ((b-k)/(b-a))
                     + (v-s)*3*(b-k)*(a-k))
                x.append(g / ((b-t[0]) ** 2))
    if kind == "nb":
        def likelihood(k):
            z = model["log_prior"][k]
            for v, mu, var in zip(x, model["mu"][k], model["variance"][k], strict=True):
                d = v - mu
                z -= .5 * (math.log(2 * math.pi * var) + d*d/var)
            return z
        return sigmoid(likelihood(1) - likelihood(0))
    if kind == "mlp":
        for i, layer in enumerate(model["layers"]):
            fn = sigmoid if i == len(model["layers"]) - 1 else math.tanh
            y = []
            for row, bias in zip(layer["matrix"], layer["bias"], strict=True):
                z = bias
                for v, w in zip(x, row, strict=True):
                    z += w*v
                y.append(fn(z))
            x = y
        return x[0]
    if kind == "gb":
        z = model["intercept"]
        for tree in model["trees"]:
            z += model["rate"] * leaf(tree, x)
        return sigmoid(z)
    if kind in ("stack", "blending"):
        x = [score(base, x) for base in model["bases"]]
    elif kind not in ("logistic", "firth", "lda", "svm", "gam", "lasso_logit", "ridge", "elastic_net"):
        raise ValueError("Unsupported model")
    beta = model["beta"]
    z = beta[0]
    for b, v in zip(beta[1:], x, strict=True):
        z += b * v
    return sigmoid(z)


def encode(data, values):
    x = [0.] * len(data["model"]["columns"])
    outside = []
    for field in data["fields"]:
        name = field["name"]
        raw = values[name]
        if raw is None:
            raise ValueError("Missing input")
        if "levels" in field:
            j = field["levels"].index(str(raw))
            if j:
                x[field["indices"][j-1]] = 1.
        else:
            v = float(raw)
            if not math.isfinite(c_float(v).value):
                raise ValueError("Invalid number")
            if not field["min"] <= v <= field["max"]:
                outside.append(name)
            x[field["indices"][0]] = v
    return x, outside


def probability(model, x):
    p = score(model, x)
    if not 0 <= p <= 1:
        raise ValueError("Invalid probability")
    return p


def predict(data, values):
    x, outside = encode(data, values)
    return probability(data["model"], x), outside


def profile(data):
    """A synthetic reference on the training support. Never an uploaded row."""
    return {field["name"]: field["reference"] for field in data["fields"]}


def explain(data, values):
    """Grouped, single-reference SHAP on the event probability scale.

    A category is one player, even if encoded by several columns. All coalitions
    are scored with the same frozen predictor used for the headline estimate.
    """
    import random
    from functools import lru_cache
    fields = data["fields"]
    ref, _ = encode(data, profile(data))
    obs, _ = encode(data, values)
    active = [j for j, f in enumerate(fields) if any(ref[i] != obs[i] for i in f["indices"])]
    n = len(active)
    phi = [0.] * len(fields)

    @lru_cache(maxsize=512)
    def value(mask):
        x = ref.copy()
        for k, j in enumerate(active):
            if mask & (1 << k):
                for i in fields[j]["indices"]:
                    x[i] = obs[i]
        return probability(data["model"], x)

    base = value(0)
    if n <= 8:
        method = "exact"
        for mask in range((1 << n) - 1):
            size = mask.bit_count()
            w = 1 / (n * math.comb(n - 1, size))
            before = value(mask)
            for k, j in enumerate(active):
                if not mask & (1 << k):
                    phi[j] += w * (value(mask | (1 << k)) - before)
    else:
        method = "paired"
        rng = random.Random(2026)
        order = list(range(n))
        for _ in range(16):
            rng.shuffle(order)
            for path in (order, reversed(order)):
                mask, before = 0, base
                for k in path:
                    mask |= 1 << k
                    after = value(mask)
                    phi[active[k]] += (after - before) / 32
                    before = after
    if not math.isclose(base + math.fsum(phi), probability(data["model"], obs), abs_tol=1e-10):
        raise ValueError("Inconsistent SHAP decomposition")
    return base, phi, method


REGRESSION = {"logistic", "firth", "lasso_logit", "ridge", "elastic_net"}


def nomogram(data, values):
    """One attainable range per original field, in the study nomogram's point units."""
    model = data["model"]
    if model["kind"] not in REGRESSION:
        return None
    x, outside = encode(data, values)
    if outside:
        return None
    beta = model["beta"]
    center = model.get("center", [0.] * len(x))
    scale = model.get("scale", [1.] * len(x))
    # Subtract the training center before rescaling. Expanding the intercept
    # first can lose the entire change for large but tightly spaced inputs.
    coef, intercept = beta[1:], beta[0]

    def contribution(i, raw):
        return coef[i] * ((raw - center[i])/scale[i])

    rows = []
    for f in data["fields"]:
        ii = f["indices"]
        if "levels" in f:
            terms = [math.fsum(contribution(i, float(i == selected)) for i in ii)
                     for selected in [None, *ii]]
        else:
            terms = [contribution(ii[0], f[key]) for key in ("min", "max")]
        term = math.fsum(contribution(i, x[i]) for i in ii)
        rows.append(dict(field=f, terms=terms, term=term, low=min(terms), high=max(terms)))
    span = max(r["high"] - r["low"] for r in rows)
    if span <= 0:
        return None
    unit = span/100
    offset = intercept + math.fsum(r["low"] for r in rows)
    for r in rows:
        r["ticks"] = [(t-r["low"])/unit for t in r["terms"]]
        r["points"] = (r["term"]-r["low"])/unit
    total = math.fsum(r["points"] for r in rows)
    limit = math.fsum(max(r["ticks"]) for r in rows)
    eta = offset + total * unit
    if not math.isclose(sigmoid(eta), probability(model, x), abs_tol=1e-10):
        raise ValueError("Inconsistent point scale")
    return dict(rows=rows, total=total, limit=limit, intercept=intercept,
                eta=eta, offset=offset, unit=unit, coefficients=coef)
