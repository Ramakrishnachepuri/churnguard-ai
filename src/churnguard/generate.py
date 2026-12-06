"""Synthetic SaaS data generator with seeded churn drivers.

The generator simulates a B2B subscription business month by month. Every customer
has latent traits (engagement "health", payment reliability, support friction) that
drive what we observe: product usage, invoices and payment attempts, support tickets,
plan changes and, finally, cancellation. Churn is decided from the *same* latent
state that shapes the observable signals, so a model can learn it from the data
without ever seeing the latent variables themselves.

Seeded churn drivers (monthly hazard, logit scale):
  * declining engagement (health below thresholds)
  * recent failed payments and unpaid invoices (involuntary churn)
  * negative support tickets
  * recent downgrades
  * short tenure, paid-acquisition channel, Starter plan
  * Enterprise customers are stickier

A small amount of realistic dirt is injected on purpose (duplicate usage rows,
missing emails, messy ticket categories) so the staging layer and data quality
checks have something real to do.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

PLANS = pd.DataFrame(
    {
        "plan_id": ["starter", "growth", "pro", "enterprise"],
        "plan_name": ["Starter", "Growth", "Pro", "Enterprise"],
        "plan_tier": [0, 1, 2, 3],
        "list_price_monthly": [49.0, 149.0, 399.0, 1200.0],
    }
)

SIZES = np.array(["SMB", "Mid-Market", "Enterprise"])
SIZE_P = [0.62, 0.30, 0.08]
PLAN_BY_SIZE = {
    0: [0.55, 0.35, 0.10, 0.00],
    1: [0.10, 0.45, 0.40, 0.05],
    2: [0.00, 0.10, 0.40, 0.50],
}
CHANNELS = np.array(["organic", "paid_search", "partner", "outbound_sales"])
CHANNEL_P = [0.40, 0.30, 0.15, 0.15]
INDUSTRIES = np.array(
    ["E-commerce", "Fintech", "Healthcare", "Media", "Logistics", "Education", "Marketing", "Software"]
)
COUNTRIES = np.array(["US", "US", "US", "CA", "GB", "DE", "IN", "AU", "FR", "NL"])
NAME_A = ["Blue", "North", "Bright", "Swift", "Iron", "Clear", "Summit", "Nova", "Pine", "Harbor", "Atlas", "Copper"]
NAME_B = ["Labs", "Works", "Analytics", "Systems", "Logistics", "Health", "Media", "Commerce", "Cloud", "Partners"]

TICKET_SUBJECTS = {
    "billing": (
        ["Question about my latest invoice", "Update billing contact", "Need a copy of the receipt"],
        [
            "Charged twice and very frustrated",
            "Card declined again, this is unacceptable",
            "Why is billing so confusing? Considering cancelling",
        ],
    ),
    "bug": (
        ["Export shows wrong timezone", "Minor UI glitch on dashboard", "Report filter not saving"],
        [
            "Dashboard broken again, team cannot work",
            "Data sync failing for days, very disappointed",
            "Critical bug still not fixed, frustrated",
        ],
    ),
    "how_to": (
        ["How do I invite a teammate?", "Best way to schedule reports", "Thanks! Quick question on API limits"],
        ["Still confused how to set this up, onboarding was poor", "Nobody explained how this works, frustrated"],
    ),
    "feature_request": (
        ["Would love a Slack integration", "Feature idea: custom fields", "Great product, request for SSO"],
        ["Missing basic features we need, evaluating alternatives", "Competitor has this already, disappointed"],
    ),
    "account": (
        ["Change account owner", "Add SSO domain", "Update company name"],
        ["Want to cancel our subscription", "How do we downgrade? Too expensive for us"],
    ),
}
CATEGORIES = list(TICKET_SUBJECTS)


@dataclass
class GeneratorConfig:
    seed: int = 42
    start: str = "2024-01-01"
    months: int = 24
    n_initial: int = 1800
    monthly_signups: int = 110


NAT = np.datetime64("NaT", "D")


def _days(k) -> np.timedelta64:
    return np.timedelta64(int(k), "D")


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _month_starts(start: str, months: int) -> list[pd.Timestamp]:
    return list(pd.date_range(start, periods=months + 1, freq="MS"))


def generate(config: GeneratorConfig | None = None) -> dict[str, pd.DataFrame]:
    """Run the simulation and return raw tables as DataFrames."""
    cfg = config or GeneratorConfig()
    rng = np.random.default_rng(cfg.seed)
    month_edges = _month_starts(cfg.start, cfg.months)
    sim_start, sim_end = month_edges[0], month_edges[-1]  # sim_end is exclusive
    n = cfg.n_initial + cfg.monthly_signups * cfg.months

    # ---- static customer attributes -------------------------------------------------
    signup = np.empty(n, dtype="datetime64[D]")
    init_offsets = rng.integers(1, 900, cfg.n_initial)
    signup[: cfg.n_initial] = np.datetime64(sim_start.date(), "D") - init_offsets.astype("timedelta64[D]")
    signup_month = np.full(n, -1)
    for m in range(cfg.months):
        lo = cfg.n_initial + m * cfg.monthly_signups
        hi = lo + cfg.monthly_signups
        days = (month_edges[m + 1] - month_edges[m]).days
        signup[lo:hi] = np.datetime64(month_edges[m].date(), "D") + rng.integers(0, days, cfg.monthly_signups).astype(
            "timedelta64[D]"
        )
        signup_month[lo:hi] = m

    size = rng.choice(3, n, p=SIZE_P)
    plan = np.array([rng.choice(4, p=PLAN_BY_SIZE[s]) for s in size])
    seat_mult = np.where(
        size == 0, rng.uniform(1, 1.5, n), np.where(size == 1, rng.uniform(1, 2.5, n), rng.uniform(1.5, 4, n))
    )
    channel = rng.choice(len(CHANNELS), n, p=CHANNEL_P)
    base_usage = rng.lognormal(np.log(8), 0.5, n) * np.array([1.0, 3.0, 10.0])[size]
    health = rng.lognormal(0.0, 0.25, n)
    pay_risk = np.where(rng.random(n) < 0.12, rng.beta(2, 8, n), rng.beta(1, 40, n))
    friction = rng.gamma(1.5, 0.5, n)
    decline_start = np.where(rng.random(n) < 0.35, rng.integers(0, cfg.months, n), -1)
    declining = np.zeros(n, dtype=bool)

    prices = PLANS["list_price_monthly"].to_numpy()
    mrr = np.round(prices[plan] * seat_mult, 2)
    churned = np.zeros(n, dtype=bool)
    churn_date = np.full(n, NAT, dtype="datetime64[D]")
    pending_churn = np.full(n, NAT, dtype="datetime64[D]")

    fails_hist = np.zeros((cfg.months, n))
    unpaid_hist = np.zeros((cfg.months, n))
    neg_hist = np.zeros((cfg.months, n))
    down_hist = np.zeros((cfg.months, n))

    subs: list[dict] = []
    current_sub = np.full(n, -1)

    def open_sub(i: int, start: np.datetime64) -> None:
        subs.append(
            {
                "subscription_id": f"S{len(subs) + 1:06d}",
                "customer_id": f"C{i + 1:05d}",
                "plan_id": PLANS["plan_id"][plan[i]],
                "start_date": start,
                "end_date": NAT,
                "mrr": float(mrr[i]),
                "end_reason": None,
            }
        )
        current_sub[i] = len(subs) - 1

    for i in range(cfg.n_initial):
        open_sub(i, signup[i])

    usage_frames: list[pd.DataFrame] = []
    invoices: list[tuple] = []
    payments: list[tuple] = []
    tickets: list[tuple] = []
    all_weeks = pd.date_range(sim_start - pd.Timedelta(days=sim_start.weekday()), sim_end, freq="W-MON")

    for m in range(cfg.months):
        m_start, m_end = month_edges[m], month_edges[m + 1]
        m_start_d, m_end_d = np.datetime64(m_start.date(), "D"), np.datetime64(m_end.date(), "D")
        new = np.where(signup_month == m)[0]
        for i in new:
            open_sub(i, signup[i])

        # customers whose cancellation was decided last month leave on their churn date
        leaving = ~np.isnat(pending_churn) & (pending_churn < m_end_d)
        for i in np.where(leaving)[0]:
            churned[i] = True
            churn_date[i] = pending_churn[i]
            s = subs[current_sub[i]]
            s["end_date"], s["end_reason"] = pending_churn[i], "churn"
            pending_churn[i] = NAT

        active = (signup < m_end_d) & ~churned & ~leaving
        idx = np.where(active)[0]

        # ---- weekly product usage ---------------------------------------------------
        weeks = all_weeks[(all_weeks >= m_start) & (all_weeks < m_end)]
        if len(weeks) and len(idx):
            w = np.array(weeks.values.astype("datetime64[D]"))
            eligible = (w[None, :] + _days(6)) >= signup[idx][:, None]
            lam = (base_usage[idx] * health[idx])[:, None] * rng.lognormal(0, 0.25, (len(idx), len(w)))
            for etype, mult in (("session", 1.0), ("core_action", 1.8), ("report_export", 0.15)):
                counts = rng.poisson(lam * mult) * eligible
                r, c = np.nonzero(counts)
                usage_frames.append(
                    pd.DataFrame(
                        {
                            "customer_id": [f"C{i + 1:05d}" for i in idx[r]],
                            "event_date": w[c],
                            "event_type": etype,
                            "event_count": counts[r, c],
                        }
                    )
                )

        # ---- billing ----------------------------------------------------------------
        distress = np.where(health < 0.6, 1.6, 1.0)
        for i in idx:
            anchor = min(int(str(signup[i])[8:10]), 28)
            inv_date = m_start_d + _days(anchor - 1)
            if inv_date < signup[i]:
                continue
            inv_id = f"I{len(invoices) + 1:07d}"
            invoices.append((inv_id, f"C{i + 1:05d}", subs[current_sub[i]]["subscription_id"], inv_date, float(mrr[i])))
            p_fail = min(pay_risk[i] * distress[i], 0.95)
            attempt_date = inv_date
            n_fail = 0
            for attempt, (delay, retry_fail) in enumerate(((0, p_fail), (3, 0.55), (7, 0.5))):
                attempt_date = attempt_date + _days(delay)
                failed = rng.random() < (retry_fail if attempt else p_fail)
                reason = rng.choice(["card_declined", "insufficient_funds", "expired_card"]) if failed else None
                payments.append(
                    (
                        f"P{len(payments) + 1:07d}",
                        inv_id,
                        f"C{i + 1:05d}",
                        attempt_date,
                        float(mrr[i]),
                        "failed" if failed else "succeeded",
                        reason,
                    )
                )
                if not failed:
                    break
                n_fail += 1
            fails_hist[m, i] = n_fail
            unpaid_hist[m, i] = float(n_fail == 3)

        # ---- support tickets --------------------------------------------------------
        rate = 0.12 + 0.25 * friction[idx] + 0.35 * (health[idx] < 0.6) + 0.6 * (fails_hist[m, idx] > 0)
        n_tickets = np.minimum(rng.poisson(rate), 4)
        days_in_month = (m_end - m_start).days
        for i, k in zip(idx, n_tickets, strict=False):
            for _ in range(k):
                created = m_start_d + _days(rng.integers(0, days_in_month))
                if created < signup[i]:
                    continue
                created_ts = pd.Timestamp(created) + pd.Timedelta(minutes=int(rng.integers(0, 1440)))
                weights = np.array([1.0, 1.2, 1.0, 0.6, 0.4])
                if fails_hist[m, i] > 0:
                    weights[0] += 2.0
                cat = CATEGORIES[rng.choice(5, p=weights / weights.sum())]
                p_neg = _sigmoid(-1.4 + 1.6 * (health[i] < 0.6) + 1.0 * (fails_hist[m, i] > 0) + 0.5 * friction[i])
                negative = rng.random() < p_neg
                subject = rng.choice(TICKET_SUBJECTS[cat][1 if negative else 0])
                frt = float(np.round(rng.lognormal(np.log(6), 0.8), 1))
                resolved = (
                    None if rng.random() < 0.05 else created_ts + pd.Timedelta(hours=frt * float(rng.uniform(1.5, 6)))
                )
                csat = None
                if resolved is not None and rng.random() < 0.55:
                    csat = int(
                        rng.choice([1, 2, 3], p=[0.4, 0.4, 0.2])
                        if negative
                        else rng.choice([3, 4, 5], p=[0.2, 0.4, 0.4])
                    )
                priority = rng.choice(["low", "normal", "high", "urgent"], p=[0.25, 0.5, 0.18, 0.07])
                if rng.random() < 0.02:  # injected dirt: messy category formatting
                    cat = f"  {cat.upper()} "
                tickets.append(
                    (
                        f"T{len(tickets) + 1:06d}",
                        f"C{i + 1:05d}",
                        created_ts,
                        cat,
                        priority,
                        subject,
                        frt,
                        resolved,
                        csat,
                    )
                )
                neg_hist[m, i] += float(negative or (csat is not None and csat <= 2))

        # ---- plan changes (not in the signup month) --------------------------------
        existing = idx[signup_month[idx] != m]
        u = rng.random(len(existing))
        h, f = health[existing], fails_hist[m, existing]
        p_down = np.where(plan[existing] > 0, 0.005 + 0.07 * (h < 0.65) + 0.04 * (f > 0), 0.0)
        p_up = np.where(plan[existing] < 3, 0.004 + 0.05 * (h > 1.25), 0.0)
        for i, uu, pd_, pu in zip(existing, u, p_down, p_up, strict=False):
            if uu < pd_:
                delta, reason = -1, "downgrade"
            elif uu < pd_ + pu:
                delta, reason = 1, "upgrade"
            else:
                continue
            change = m_start_d + _days(rng.integers(0, days_in_month))
            s = subs[current_sub[i]]
            s["end_date"], s["end_reason"] = change, reason
            plan[i] += delta
            mrr[i] = np.round(prices[plan[i]] * seat_mult[i], 2)
            open_sub(i, change)
            if delta < 0:
                down_hist[m, i] = 1.0

        # ---- churn decision (effective next month) ---------------------------------
        prev = max(m - 1, 0)
        fails_recent = fails_hist[m, idx] + 0.5 * fails_hist[prev, idx]
        neg_recent = neg_hist[m, idx] + neg_hist[prev, idx]
        down_recent = down_hist[max(m - 2, 0) : m + 1, idx].max(axis=0)
        tenure_m = (m_end_d - signup[idx]).astype(int) / 30.4
        h = health[idx]
        logit = (
            -4.6
            + 2.0 * (h < 0.45)
            + 1.1 * ((h >= 0.45) & (h < 0.75))
            + 0.45 * np.minimum(fails_recent, 3)
            + 1.4 * unpaid_hist[m, idx]
            + 0.55 * np.minimum(neg_recent, 3)
            + 0.9 * down_recent
            + 0.7 * (tenure_m < 4)
            + 0.35 * (channel[idx] == 1)
            - 0.6 * (size[idx] == 2)
            + 0.3 * (plan[idx] == 0)
            + rng.normal(0, 0.6, len(idx))
        )
        decide = rng.random(len(idx)) < _sigmoid(logit)
        next_days = (month_edges[m + 2] - m_end).days if m + 2 < len(month_edges) else 28
        for i in idx[decide]:
            date = m_end_d + _days(rng.integers(0, min(next_days, 28)))
            if date < np.datetime64(sim_end.date(), "D"):
                pending_churn[i] = date

        # ---- latent state evolves -----------------------------------------------
        declining |= decline_start == m
        recover = declining & (rng.random(n) < 0.12)
        declining &= ~recover
        health *= np.exp(rng.normal(0, 0.08, n))
        health = np.where(declining, health * rng.uniform(0.72, 0.9, n), health + 0.15 * (1 - health))
        health = np.maximum(health, 0.05)

    # ---- assemble tables ----------------------------------------------------------------
    ids = [f"C{i + 1:05d}" for i in range(n)]
    slug = [f"{NAME_A[i % len(NAME_A)]}{NAME_B[(i // 7) % len(NAME_B)]}{i + 1}".lower() for i in range(n)]
    emails = np.array([f"ops@{s}.example.com" for s in slug], dtype=object)
    emails[rng.random(n) < 0.01] = None  # injected dirt: missing contact emails
    customers = pd.DataFrame(
        {
            "customer_id": ids,
            "company_name": [f"{NAME_A[i % len(NAME_A)]} {NAME_B[(i // 7) % len(NAME_B)]} {i + 1}" for i in range(n)],
            "contact_email": emails,
            "industry": rng.choice(INDUSTRIES, n),
            "country": rng.choice(COUNTRIES, n),
            "company_size": SIZES[size],
            "acquisition_channel": CHANNELS[channel],
            "signup_date": pd.to_datetime(signup),
        }
    )
    subscriptions = pd.DataFrame(subs)
    for col in ("start_date", "end_date"):
        subscriptions[col] = pd.to_datetime(subscriptions[col])
    usage = pd.concat(usage_frames, ignore_index=True)
    usage["event_date"] = pd.to_datetime(usage["event_date"])
    dupes = usage.sample(frac=0.003, random_state=cfg.seed)  # injected dirt: duplicate events
    usage = pd.concat([usage, dupes], ignore_index=True)

    inv = pd.DataFrame(invoices, columns=["invoice_id", "customer_id", "subscription_id", "invoice_date", "amount"])
    inv["invoice_date"] = pd.to_datetime(inv["invoice_date"])
    pay = pd.DataFrame(
        payments,
        columns=["payment_id", "invoice_id", "customer_id", "attempted_at", "amount", "status", "failure_reason"],
    )
    pay["attempted_at"] = pd.to_datetime(pay["attempted_at"])
    tix = pd.DataFrame(
        tickets,
        columns=[
            "ticket_id",
            "customer_id",
            "created_at",
            "category",
            "priority",
            "subject",
            "first_response_hours",
            "resolved_at",
            "csat_score",
        ],
    )
    tix["created_at"] = pd.to_datetime(tix["created_at"]).dt.floor("s")
    tix["resolved_at"] = pd.to_datetime(tix["resolved_at"]).dt.floor("s")
    tix["csat_score"] = tix["csat_score"].astype("Int64")

    return {
        "customers": customers,
        "plans": PLANS.copy(),
        "subscriptions": subscriptions,
        "invoices": inv,
        "payments": pay,
        "usage_events": usage,
        "support_tickets": tix,
    }


def write_raw(tables: dict[str, pd.DataFrame], raw_dir: Path) -> dict[str, int]:
    """Write raw tables as Parquet files (the 'landing zone')."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    counts = {}
    for name, df in tables.items():
        df.to_parquet(raw_dir / f"{name}.parquet", index=False)
        counts[name] = len(df)
    return counts
