from fastapi import FastAPI
from datetime import datetime, timezone
from typing import Optional, Any, Dict, List, Tuple
import uuid
import re

app = FastAPI(title="magicpin AI Bot")

# ============================================================
# IN-MEMORY STORAGE
# ============================================================

contexts = {
    "category": {},
    "merchant": {},
    "customer": {},
    "trigger": {},
}

versions = {
    "category": {},
    "merchant": {},
    "customer": {},
    "trigger": {},
}

# conversation_id -> {
#   merchant_id, customer_id, trigger_id, kind, facts (list[str]),
#   history: [{"role": "bot"/"merchant", "body": str}], created_at
# }
conversations = {}

# Detects repeated automated replies even when the judge uses a
# different conversation_id per test turn.
recent_auto_replies = {}

# Anti-spam / suppression tracking.
# suppression_key -> {"trigger_version": int, "sent_at": iso}
# Only re-send once the underlying trigger context version increases
# (i.e. the data meaningfully changed), not just because it's still
# "available" on a later tick.
sent_suppressions = {}

started_at = datetime.now(timezone.utc)


# ============================================================
# GENERIC SAFE-EXTRACTION HELPERS
# ============================================================

def now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (dict, list)):
        return ""
    return str(value).strip()


def first_nonempty(*values) -> str:
    for value in values:
        text = safe_text(value)
        if text:
            return text
    return ""


def p(payload: Any, key: str, default: Any = None) -> Any:
    """Safe payload field getter. Treats '', None, [], {} as absent."""
    if not isinstance(payload, dict):
        return default
    val = payload.get(key, default)
    if val in (None, "", [], {}):
        return default
    return val


def is_placeholder(payload: Any) -> bool:
    """True for the expanded dataset's generated triggers, whose
    payload is only {"placeholder": true, "metric_or_topic": kind} —
    i.e. no real facts to extract, must fall back to merchant/customer
    entity data instead of inventing trigger-specific numbers."""
    return isinstance(payload, dict) and payload.get("placeholder") is True


def format_number(value: Any) -> str:
    if value is None:
        return ""
    try:
        if isinstance(value, bool):
            return ""
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, int):
            return f"{value:,}"
        if isinstance(value, str):
            cleaned = value.strip()
            if cleaned.endswith("%"):
                return cleaned
            try:
                number = float(cleaned)
                if number.is_integer():
                    return f"{int(number):,}"
                return f"{number:,.2f}"
            except Exception:
                return cleaned
        return str(value)
    except Exception:
        return str(value)


def pct(value: Any) -> Optional[str]:
    """Format a fraction (0.15, -0.5) as a signed percent string."""
    try:
        v = round(float(value) * 100)
    except Exception:
        return None
    sign = "+" if v > 0 else ""
    return f"{sign}{v}%"


def window_label(w: Any) -> str:
    if not w:
        return "week"
    m = re.match(r"(\d+)\s*d", str(w))
    if m:
        n = m.group(1)
        return f"{n} day" + ("" if n == "1" else "s")
    return str(w)


def humanize_token(s: Any) -> str:
    """Turn an internal identifier like 'd_2026W17_jida_fluoride' or
    'kids_yoga_summer_camp' into readable words, without inventing
    content beyond what the token already encodes."""
    if not s:
        return ""
    text = str(s)
    text = re.sub(r"^d_\d{4}W\d+_", "", text)  # strip digest id prefix
    text = text.replace("_", " ").strip()
    return text


def humanize_topic(s: Any) -> str:
    """Sentence-case a token into readable prose. Deliberately does NOT
    guess which short words are acronyms (that produced false positives
    like 'IN'/'THIS'/'WEEK') — plain sentence case is more reliably
    readable than a wrong heuristic."""
    text = humanize_token(s)
    if not text:
        return text
    return text[0].upper() + text[1:]


def fmt_date(s: Any) -> str:
    if not s:
        return ""
    try:
        text = str(s).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        return dt.strftime("%d %b %Y")
    except Exception:
        return str(s)


def sent(text: str) -> str:
    """Ensure a clause ends with terminal punctuation, add a trailing
    space (for clause-joining), and collapse to nothing if empty."""
    text = re.sub(r"\s+", " ", text or "").strip()
    if not text:
        return ""
    if text[-1] not in ".!?":
        text += "."
    return text + " "


def stable_hash(key: str) -> int:
    return sum(ord(c) for c in (key or "x"))


def pick_variant(options: List[str], key: str) -> str:
    if not options:
        return ""
    return options[stable_hash(key) % len(options)]


def clean_sentence(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    if text and text[-1] not in ".!?":
        text += "."
    return text


# ============================================================
# MERCHANT / CUSTOMER / CATEGORY FIELD ACCESS
# ============================================================

def get_merchant_name(merchant: dict) -> str:
    identity = merchant.get("identity") or {}
    return first_nonempty(identity.get("name"), merchant.get("name"), "your business")


def get_owner_name(merchant: dict) -> str:
    identity = merchant.get("identity") or {}
    return first_nonempty(identity.get("owner_first_name"), identity.get("owner_name"))


def get_locality(merchant: dict) -> str:
    identity = merchant.get("identity") or {}
    return first_nonempty(identity.get("locality"), identity.get("city"))


def get_city(merchant: dict) -> str:
    identity = merchant.get("identity") or {}
    return first_nonempty(identity.get("city"))


def get_category_slug(merchant: dict, category: dict) -> str:
    return first_nonempty(merchant.get("category_slug"), category.get("slug"), "")


def get_performance(merchant: dict) -> dict:
    return merchant.get("performance") or {}


def get_delta_7d(merchant: dict) -> dict:
    return get_performance(merchant).get("delta_7d") or {}


def get_subscription(merchant: dict) -> dict:
    return merchant.get("subscription") or {}


def get_signals(merchant: dict) -> List[str]:
    signals = merchant.get("signals", [])
    if not isinstance(signals, list):
        return []
    return [safe_text(x) for x in signals if safe_text(x)]


def get_active_offers(merchant: dict) -> List[str]:
    offers = merchant.get("offers", [])
    if not isinstance(offers, list):
        return []
    out = []
    for offer in offers:
        if not isinstance(offer, dict):
            continue
        if str(offer.get("status", "")).lower() == "active":
            title = first_nonempty(offer.get("title"), offer.get("name"))
            if title:
                out.append(title)
    return out


def get_review_themes(merchant: dict) -> List[dict]:
    themes = merchant.get("review_themes", [])
    return [t for t in themes if isinstance(t, dict)] if isinstance(themes, list) else []


def top_review_theme(merchant: dict, sentiment: Optional[str] = None) -> Optional[dict]:
    themes = get_review_themes(merchant)
    if sentiment:
        themes = [t for t in themes if t.get("sentiment") == sentiment]
    if not themes:
        return None
    themes = sorted(themes, key=lambda t: t.get("occurrences_30d", 0) or 0, reverse=True)
    return themes[0]


def get_customer_name(customer: Optional[dict]) -> str:
    if not customer:
        return "this customer"
    identity = customer.get("identity") or {}
    return first_nonempty(identity.get("name"), "this customer")


def get_customer_relationship(customer: Optional[dict]) -> dict:
    if not customer:
        return {}
    return customer.get("relationship") or {}


def best_delta_metric(merchant: dict, prefer_sign: Optional[str] = None) -> Optional[Tuple[str, float]]:
    """Metric change from merchant.performance.delta_7d, used only as a
    fallback when the trigger payload itself is a placeholder (no
    trigger-specific numbers to use).

    prefer_sign biases the choice toward metrics matching the trigger
    kind's own direction ("positive" for a spike trigger, "negative"
    for a dip trigger) so a placeholder perf_dip trigger doesn't end up
    reporting a rise just because that happened to be the largest
    number available. Falls back to largest-magnitude if no metric
    matches the preferred sign.
    """
    delta = get_delta_7d(merchant)
    candidates = []
    for k, v in delta.items():
        try:
            v = float(v)
        except Exception:
            continue
        candidates.append((k.replace("_pct", ""), v))
    if not candidates:
        return None
    pool = candidates
    if prefer_sign == "positive":
        matching = [c for c in candidates if c[1] >= 0]
        pool = matching or candidates
    elif prefer_sign == "negative":
        matching = [c for c in candidates if c[1] < 0]
        pool = matching or candidates
    return max(pool, key=lambda c: abs(c[1]))


def owner_display(merchant: dict, category_slug: str) -> str:
    name = get_owner_name(merchant)
    if not name:
        return ""
    if category_slug == "dentists" and not name.lower().startswith("dr"):
        return f"Dr. {name}"
    return name


def build_intro(merchant: dict, category_slug: str) -> str:
    name = get_merchant_name(merchant)
    owner = owner_display(merchant, category_slug)
    loc = get_locality(merchant)
    intro = f"{owner} at {name}" if owner else name
    if loc:
        intro += f" in {loc}"
    return intro


# ============================================================
# CATEGORY VOICE PROFILES (keyed by the dataset's actual 5 slugs)
# ============================================================

CATEGORY_VOICE = {
    "dentists": {
        "unit": "patients",
        "spike_action": "turn this into booked appointments while search interest is high",
        "dip_action": "check whether your listing or booking flow is losing patients before it compounds",
        "closing_positive": ["Shall I set that up?", "Want me to get that scheduled?"],
        "closing_negative": ["Want me to fix that today?", "Shall I take care of it?"],
        "closing_info": ["Want the details?", "Should I send you the specifics?"],
    },
    "salons": {
        "unit": "walk-ins",
        "spike_action": "turn this browsing interest into booked appointments this week",
        "dip_action": "get a fresh offer in front of your regulars to bring footfall back",
        "closing_positive": ["Shall I put it live?", "Want me to set that up for you?"],
        "closing_negative": ["Want me to sort that out?", "Shall I get that moving?"],
        "closing_info": ["Want me to share more?", "Should I walk you through it?"],
    },
    "restaurants": {
        "unit": "diners",
        "spike_action": "push this extra attention into orders before it cools off",
        "dip_action": "get a combo or offer in front of nearby diners today",
        "closing_positive": ["Want me to push it live?", "Ready for me to set it up?"],
        "closing_negative": ["Want me to handle that now?", "Shall I fix it today?"],
        "closing_info": ["Want the full breakdown?", "Should I send details?"],
    },
    "gyms": {
        "unit": "members",
        "spike_action": "convert this interest into trial sign-ups this week",
        "dip_action": "run a short win-back push before the dip compounds",
        "closing_positive": ["Ready to launch it?", "Want me to get it moving?"],
        "closing_negative": ["Want me to start that today?", "Shall I set it in motion?"],
        "closing_info": ["Want the details?", "Should I break it down for you?"],
    },
    "pharmacies": {
        "unit": "customers",
        "spike_action": "make sure stock and timing are visible so this converts to calls",
        "dip_action": "refresh your listing so nearby searches find you again",
        "closing_positive": ["Shall I go ahead?", "Want me to set that up?"],
        "closing_negative": ["Want me to take care of that?", "Shall I action it now?"],
        "closing_info": ["Want the full list?", "Should I send specifics?"],
    },
}

DEFAULT_VOICE = {
    "unit": "customers",
    "spike_action": "capitalize on this before interest fades",
    "dip_action": "address this before it compounds",
    "closing_positive": ["Want me to go ahead?"],
    "closing_negative": ["Want me to go ahead?"],
    "closing_info": ["Want the details?"],
}


def get_voice(category_slug: str) -> dict:
    return CATEGORY_VOICE.get(category_slug, DEFAULT_VOICE)


# ============================================================
# TRIGGER-SPECIFIC MESSAGE COMPOSITION
#
# Each handler returns:
#   {"signal": str, "insight": str, "action": str, "cta": str,
#    "cta_type": str, "facts": [short strings for /v1/reply "why"]}
#
# Handlers must work in two modes:
#   ctx["real"]  True  -> trigger payload has genuine fields (25 seed
#                          triggers). Use them.
#   ctx["real"]  False -> payload is {"placeholder": true, ...} (75
#                          generated triggers). Fall back to real
#                          merchant/customer entity fields instead of
#                          fabricating trigger-specific numbers.
# ============================================================

def _metric_change(ctx: dict, positive_action_key: str, negative_action_key: str, seasonal_ok: bool = False, bias: str = "auto") -> dict:
    payload, merchant, voice, trig = ctx["payload"], ctx["merchant"], ctx["voice"], ctx["trigger"]
    facts = []
    is_seasonal = seasonal_ok and bool(p(payload, "is_expected_seasonal"))

    if ctx["real"]:
        metric = p(payload, "metric", "views")
        delta = p(payload, "delta_pct")
        window = p(payload, "window", "7d")
        baseline = p(payload, "vs_baseline")
        delta_s = pct(delta) if delta is not None else None
        signal = f"Your {metric} have moved {delta_s or 'noticeably'} over the last {window_label(window)}"
        if baseline:
            signal += f", against your usual ~{format_number(baseline)}"
        if delta_s:
            facts.append(f"{metric} {delta_s} over {window_label(window)}")
        going_up = (delta is not None and float(delta) >= 0)
    else:
        prefer = "positive" if bias == "spike" else ("negative" if bias == "dip" else None)
        best = best_delta_metric(merchant, prefer_sign=prefer)
        mismatched = best is not None and (
            (bias == "dip" and best[1] >= 0) or (bias == "spike" and best[1] < 0)
        )
        if best and not mismatched:
            metric, val = best
            signal = f"Your {metric} have moved {pct(val)} over the last 7 days"
            facts.append(f"{metric} {pct(val)} (7d)")
            going_up = val >= 0
        else:
            # No real metric actually confirms the trigger's own
            # direction (e.g. a placeholder "dip" trigger landed on a
            # merchant whose real 7d numbers are all up). Don't assert
            # a percentage that contradicts the real data — stay
            # honest and frame around the trigger kind without a
            # fabricated or contradictory number.
            signal = "Worth a check-in on your recent numbers"
            going_up = bias != "dip"
            facts.append(f"no {'dip' if bias == 'dip' else 'spike'} confirmed in current 7d metrics")

    if is_seasonal:
        note = p(payload, "season_note")
        insight = "This tracks with the usual seasonal pattern rather than something broken"
        if note:
            insight += f" ({humanize_topic(note)})"
        action = f"I'd still {voice[negative_action_key]}, just without urgency."
        cta_pool = voice["closing_info"]
    elif going_up:
        insight = f"more {voice['unit']} are noticing you than usual right now"
        driver = p(payload, "likely_driver")
        if driver:
            insight += f" — likely tied to {humanize_topic(driver)}"
        action = f"I'd recommend we {voice[positive_action_key]}."
        cta_pool = voice["closing_positive"]
    else:
        insight = f"fewer {voice['unit']} are reaching you than usual"
        action = f"I'd recommend we {voice[negative_action_key]}."
        cta_pool = voice["closing_negative"]

    return {
        "signal": signal, "insight": insight, "action": action,
        "cta": pick_variant(cta_pool, trig.get("id", "")),
        "cta_type": "open_ended", "facts": facts,
    }


def h_perf_spike(ctx):
    return _metric_change(ctx, "spike_action", "dip_action", bias="spike")


def h_perf_dip(ctx):
    return _metric_change(ctx, "spike_action", "dip_action", bias="dip")


def h_seasonal_perf_dip(ctx):
    return _metric_change(ctx, "spike_action", "dip_action", seasonal_ok=True, bias="dip")


def h_milestone_reached(ctx):
    payload, voice, trig = ctx["payload"], ctx["voice"], ctx["trigger"]
    facts = []
    if ctx["real"]:
        metric = humanize_topic(p(payload, "metric", "milestone"))
        now_v = p(payload, "value_now")
        target = p(payload, "milestone_value")
        imminent = p(payload, "is_imminent")
        if now_v is not None and target is not None:
            if imminent and float(now_v) < float(target):
                remaining = int(float(target) - float(now_v))
                signal = f"You're at {format_number(now_v)} {metric} — {remaining} away from {format_number(target)}"
            else:
                signal = f"You've crossed {format_number(target)} {metric} (now at {format_number(now_v)})"
            facts.append(f"{metric}: {format_number(now_v)}/{format_number(target)}")
        else:
            signal = f"You're closing in on a {metric} milestone"
    else:
        signal = "You're approaching a milestone worth calling out"
    insight = "That's real social proof — worth using while it's fresh, before the next review cycle resets attention."
    action = f"I'd recommend using this as proof in your next post to pull in more {voice['unit']}."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": pick_variant(voice["closing_positive"], trig.get("id", "")),
            "cta_type": "open_ended", "facts": facts}


def h_recall_due(ctx):
    payload, customer, voice, trig = ctx["payload"], ctx["customer"], ctx["voice"], ctx["trigger"]
    cust_name = get_customer_name(customer)
    facts = []
    if ctx["real"]:
        service = humanize_topic(p(payload, "service_due", "a follow-up visit"))
        last = fmt_date(p(payload, "last_service_date"))
        slots = p(payload, "available_slots") or []
        slot_label = slots[0].get("label") if slots and isinstance(slots[0], dict) else None
        signal = f"{cust_name} is due for {service}"
        if last:
            signal += f" (last visit {last})"
        if slot_label:
            action = f"I can offer {slot_label} as the first open slot."
            facts.append(f"open slot: {slot_label}")
        else:
            action = "I'd recommend a personal reminder today rather than a generic promo."
        facts.append(f"service due: {service}")
    else:
        rel = get_customer_relationship(customer)
        last_visit = fmt_date(rel.get("last_visit"))
        signal = f"{cust_name} hasn't been back for a follow-up"
        if last_visit:
            signal += f" since {last_visit}"
        action = "I'd recommend a short personal check-in today rather than a generic promo."
    insight = "A specific, personal nudge converts better than a broadcast reminder."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": pick_variant(voice["closing_positive"], trig.get("id", "") or cust_name),
            "cta_type": "open_ended", "facts": facts}


def h_chronic_refill_due(ctx):
    payload, customer, trig = ctx["payload"], ctx["customer"], ctx["trigger"]
    cust_name = get_customer_name(customer)
    facts = []
    if ctx["real"]:
        molecules = p(payload, "molecule_list") or []
        mol_text = ", ".join(str(m) for m in molecules[:3]) if molecules else "their regular medicines"
        runs_out = fmt_date(p(payload, "stock_runs_out_iso"))
        delivery_saved = p(payload, "delivery_address_saved")
        signal = f"{cust_name}'s stock of {mol_text} runs out around {runs_out}" if runs_out else f"{cust_name} is due a refill on {mol_text}"
        action = "I'd recommend a refill reminder today"
        if delivery_saved:
            action += " — their delivery address is already saved, so it's a one-tap reorder."
        else:
            action += "."
        facts.append(f"refill: {mol_text}")
        if runs_out:
            facts.append(f"stock runs out {runs_out}")
    else:
        rel = get_customer_relationship(customer)
        last_visit = fmt_date(rel.get("last_visit"))
        signal = f"{cust_name} is likely due a refill based on their usual pattern"
        if last_visit:
            signal += f" (last order {last_visit})"
        action = "I'd recommend checking in before they run out and go elsewhere."
    insight = "Chronic-refill customers who get a timely nudge rarely switch pharmacies."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to send the reminder?", "cta_type": "open_ended", "facts": facts}


def h_research_digest(ctx):
    payload, category_slug, trig = ctx["payload"], ctx["category_slug"], ctx["trigger"]
    facts = []
    if ctx["real"]:
        topic = humanize_topic(p(payload, "top_item_id", ""))
        cat = p(payload, "category", category_slug)
        signal = f"This week's {cat} research digest flagged: {topic}" if topic else f"This week's {cat} research digest has something relevant"
        if topic:
            facts.append(f"digest topic: {topic}")
    else:
        signal = f"There's a fresh item in this week's {category_slug} research digest"
    insight = "Worth a quick look before it's buried under next week's digest."
    action = "I'd recommend applying it to this week's approach rather than filing it away."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want the summary?", "cta_type": "open_ended", "facts": facts}


def h_regulation_change(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        topic = humanize_topic(p(payload, "top_item_id", "a compliance update"))
        deadline = fmt_date(p(payload, "deadline_iso"))
        signal = f"There's a compliance update: {topic}"
        if deadline:
            signal += f", deadline {deadline}"
            facts.append(f"deadline {deadline}")
        facts.append(f"topic: {topic}")
        action = "I'd recommend reviewing this well before the deadline, not the week of."
    else:
        signal = "There's a compliance update relevant to your category"
        action = "I'd recommend checking whether it applies to you."
    insight = "Missing a compliance deadline is more costly than a few minutes reviewing it now."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want the details?", "cta_type": "informational", "facts": facts}


def h_cde_opportunity(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        topic = humanize_topic(p(payload, "digest_item_id", "a CE session"))
        credits = p(payload, "credits")
        fee = p(payload, "fee")
        signal = f"There's a CE opportunity: {topic}"
        if credits:
            signal += f" ({format_number(credits)} credits)"
            facts.append(f"{format_number(credits)} CE credits")
        if fee:
            signal += f", {humanize_topic(fee)}"
    else:
        signal = "There's a continuing-education opportunity worth a look"
    insight = "Easy credits when they're free and relevant beat scrambling before renewal."
    action = "I'd recommend registering now while a slot is open."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want the registration link?", "cta_type": "informational", "facts": facts}


def h_competitor_opened(ctx):
    payload, voice = ctx["payload"], ctx["voice"]
    facts = []
    if ctx["real"]:
        name = p(payload, "competitor_name", "a new competitor")
        dist = p(payload, "distance_km")
        offer = p(payload, "their_offer")
        signal = f"{name} opened {format_number(dist)} km away" if dist else f"{name} opened nearby"
        if offer:
            signal += f", running \u201c{offer}\u201d"
            facts.append(f"their offer: {offer}")
        facts.append(f"{name}, {format_number(dist)} km away" if dist else name)
        action = "I'd recommend matching or beating that offer on your active listing before it pulls walk-ins away."
    else:
        signal = "A new competitor has opened nearby"
        action = f"I'd recommend checking your current offers still hold up against the competition to {voice['dip_action']}."
    insight = "Proximity plus a live offer is the fastest way to lose price-sensitive customers."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": pick_variant(voice["closing_negative"], ""), "cta_type": "open_ended", "facts": facts}


def h_winback_eligible(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        days = p(payload, "days_since_expiry")
        dip = p(payload, "perf_dip_pct")
        lapsed_added = p(payload, "lapsed_customers_added_since_expiry")
        parts = []
        if days:
            parts.append(f"expired {format_number(days)} days ago")
        if dip is not None:
            parts.append(f"performance down {pct(dip)} since")
        signal = "Your subscription " + ", ".join(parts) if parts else "Your subscription is lapsed"
        if lapsed_added:
            signal += f", and {format_number(lapsed_added)} more customers have gone quiet since"
            facts.append(f"{format_number(lapsed_added)} newly lapsed customers")
        if dip is not None:
            facts.append(f"perf {pct(dip)} since expiry")
    else:
        signal = "Your subscription has lapsed and visibility has likely dropped since"
    insight = "That gap tends to widen the longer it's left, not narrow."
    action = "I'd recommend renewing now to stop the drop before it costs more customers."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Shall I start the renewal?", "cta_type": "open_ended", "facts": facts}


def h_renewal_due(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        days = p(payload, "days_remaining")
        plan = p(payload, "plan")
        amount = p(payload, "renewal_amount")
        signal = f"Your {plan or 'plan'} subscription renews in {format_number(days)} days" if days else "Your subscription is coming up for renewal"
        if amount:
            signal += f" (₹{format_number(amount)})"
            facts.append(f"₹{format_number(amount)}")
        if days:
            facts.append(f"{format_number(days)} days left")
        urgent = isinstance(days, (int, float)) and days <= 14
    else:
        signal = "Your subscription is approaching renewal"
        urgent = False
    insight = "Renewing before it lapses avoids the visibility dip that follows an expiry." if urgent else "Renewing early keeps your listing uninterrupted."
    action = "I'd recommend confirming renewal now so nothing pauses."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Shall I go ahead with the renewal?", "cta_type": "open_ended", "facts": facts}


def h_dormant_with_vera(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        days = p(payload, "days_since_last_merchant_message")
        topic = humanize_topic(p(payload, "last_topic", ""))
        signal = f"It's been {format_number(days)} days since we last spoke" if days else "It's been a while since we last spoke"
        if topic:
            signal += f", about {topic}"
            facts.append(f"last topic: {topic}")
    else:
        signal = "It's been a while since your last conversation with Vera"
    insight = "Picking the thread back up beats starting a new generic nudge."
    action = "I'd recommend we pick that up where we left off."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want to continue from there?", "cta_type": "open_ended", "facts": facts}


def h_review_theme_emerged(ctx):
    payload, merchant = ctx["payload"], ctx["merchant"]
    facts = []
    if ctx["real"]:
        theme = humanize_topic(p(payload, "theme", "a recurring theme"))
        occ = p(payload, "occurrences_30d")
        trend = p(payload, "trend")
        signal = f"Customers have mentioned {theme} {format_number(occ)} times this month" if occ else f"Customers keep mentioning {theme}"
        if trend:
            signal += f" and it's {trend}"
        facts.append(f"{theme}: {format_number(occ)}x, {trend or 'trend n/a'}")
        action = f"I'd recommend addressing {theme} directly in your next few replies before it shows up in your rating."
    else:
        theme_obj = top_review_theme(merchant, sentiment="neg") or top_review_theme(merchant)
        if theme_obj:
            theme = humanize_topic(theme_obj.get("theme", ""))
            signal = f"Customers keep bringing up {theme} in reviews"
            facts.append(theme)
        else:
            signal = "A theme keeps coming up in recent customer feedback"
        action = "I'd recommend a short public reply addressing it directly."
    insight = "A theme that keeps recurring in reviews compounds if it's not addressed publicly."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to draft a reply?", "cta_type": "open_ended", "facts": facts}


def h_active_planning_intent(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        topic = humanize_topic(p(payload, "intent_topic", "the idea we discussed"))
        last_msg = p(payload, "merchant_last_message")
        signal = f"You were mid-way through planning {topic}"
        if last_msg:
            facts.append(f"you said: \u201c{last_msg}\u201d")
        facts.append(f"topic: {topic}")
        action = f"I'd recommend we turn {topic} into a concrete draft now, while it's still front of mind."
    else:
        signal = "You had a planning conversation in progress"
        action = "I'd recommend we pick it back up with a concrete next step."
    insight = "Unfinished plans lose momentum fast — best to convert intent into a draft while it's fresh."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to draft it now?", "cta_type": "open_ended", "facts": facts}


def h_customer_lapsed(ctx):
    payload, customer, voice, trig = ctx["payload"], ctx["customer"], ctx["voice"], ctx["trigger"]
    cust_name = get_customer_name(customer)
    facts = []
    if ctx["real"]:
        days = p(payload, "days_since_last_visit")
        focus = p(payload, "previous_focus")
        months = p(payload, "previous_membership_months")
        signal = f"{cust_name} hasn't been in for {format_number(days)} days" if days else f"{cust_name} has gone quiet"
        if focus:
            signal += f" (previously focused on {humanize_topic(focus)}"
            if months:
                signal += f", {format_number(months)} months active"
            signal += ")"
            facts.append(f"focus: {humanize_topic(focus)}")
        if days:
            facts.append(f"{format_number(days)} days since last visit")
    else:
        rel = get_customer_relationship(customer)
        last_visit = fmt_date(rel.get("last_visit"))
        signal = f"{cust_name} has gone quiet"
        if last_visit:
            signal += f" — last seen {last_visit}"
    insight = "A specific win-back beats a blanket discount for someone who already knew what they wanted."
    action = "I'd recommend reaching out with something tied to what they came for before."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": pick_variant(voice["closing_positive"], trig.get("id", "") or cust_name),
            "cta_type": "open_ended", "facts": facts}


def h_trial_followup(ctx):
    payload, customer, trig = ctx["payload"], ctx["customer"], ctx["trigger"]
    cust_name = get_customer_name(customer)
    facts = []
    if ctx["real"]:
        trial_date = fmt_date(p(payload, "trial_date"))
        options = p(payload, "next_session_options") or []
        next_label = options[0].get("label") if options and isinstance(options[0], dict) else None
        signal = f"{cust_name} completed a trial" + (f" on {trial_date}" if trial_date else "")
        if next_label:
            action = f"I'd recommend offering {next_label} as the next session while the trial is still fresh."
            facts.append(f"next slot: {next_label}")
        else:
            action = "I'd recommend a follow-up today while the trial is still fresh."
    else:
        signal = f"{cust_name} tried a session recently and hasn't booked a follow-up"
        action = "I'd recommend a quick nudge before the momentum fades."
    insight = "Trial-to-paid conversion drops fast after the first week without a follow-up."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to send it?", "cta_type": "open_ended", "facts": facts}


def h_wedding_package_followup(ctx):
    payload, customer = ctx["payload"], ctx["customer"]
    cust_name = get_customer_name(customer)
    facts = []
    if ctx["real"]:
        wedding_date = fmt_date(p(payload, "wedding_date"))
        days_to = p(payload, "days_to_wedding")
        next_step = humanize_topic(p(payload, "next_step_window_open", "the next package step"))
        signal = f"{cust_name}'s wedding is {format_number(days_to)} days out" if days_to else f"{cust_name} has a wedding coming up"
        if wedding_date:
            signal += f" ({wedding_date})"
        action = f"I'd recommend opening the {next_step} conversation now, while there's still runway before the date."
        facts.append(f"{format_number(days_to)} days to wedding" if days_to else "wedding upcoming")
        facts.append(next_step)
    else:
        signal = f"{cust_name} has a bridal package in progress"
        action = "I'd recommend checking in on the next step before the date gets close."
    insight = "Bridal follow-ups booked early avoid the last-minute rush that hurts service quality."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to reach out to her?", "cta_type": "open_ended", "facts": facts}


def h_supply_alert(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        molecule = p(payload, "molecule", "a medicine")
        batches = p(payload, "affected_batches") or []
        mfr = p(payload, "manufacturer")
        signal = f"There's a supply alert on {molecule}"
        if batches:
            signal += f" — batches {', '.join(str(b) for b in batches[:2])}"
        if mfr:
            signal += f" ({mfr})"
        facts.append(f"{molecule}, batches {batches[:2]}")
        action = "I'd recommend pulling the customer list on that molecule and flagging it before any more are dispensed."
    else:
        signal = "There's a supply-chain alert relevant to your stock"
        action = "I'd recommend checking your current stock against the alert."
    insight = "Getting ahead of a recall protects patients and keeps you compliant."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want the filtered customer list?", "cta_type": "open_ended", "facts": facts}


def h_category_seasonal(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        trends = p(payload, "trends") or []
        top = trends[:2]
        top_text = ", ".join(humanize_topic(t) for t in top) if top else "seasonal demand shifts"
        signal = f"Seasonal demand is shifting: {top_text}"
        facts.append(top_text)
        action = "I'd recommend adjusting shelf placement toward the rising items this week."
    else:
        signal = "There's a seasonal demand shift worth checking your stock against"
        action = "I'd recommend reviewing what's trending for your category this season."
    insight = "Shelf placement that lags the season loses sales to whoever adjusts first."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want the full trend list?", "cta_type": "open_ended", "facts": facts}


def h_gbp_unverified(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        path = humanize_topic(p(payload, "verification_path", "verification"))
        uplift = p(payload, "estimated_uplift_pct")
        signal = "Your listing still isn't verified"
        if uplift:
            signal += f" — verified listings in your category see roughly {pct(uplift)} more visibility"
            facts.append(f"est. uplift {pct(uplift)}")
        action = f"I'd recommend starting {path} today — it's a one-time step."
    else:
        signal = "Your listing still isn't verified, which likely caps your visibility"
        action = "I'd recommend starting verification today."
    insight = "Unverified listings consistently rank behind verified competitors in the same locality."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to start it?", "cta_type": "open_ended", "facts": facts}


def h_ipl_match_today(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        match = p(payload, "match", "tonight's match")
        venue = p(payload, "venue")
        signal = f"{match} is on tonight"
        if venue:
            signal += f" at {venue}"
        facts.append(match)
        action = "I'd recommend a match-night offer live before kickoff, not after."
    else:
        signal = "There's a match-night opportunity worth capitalizing on"
        action = "I'd recommend a same-day offer while there's still time before kickoff."
    insight = "Match nights spike delivery orders for a few hours — timing the offer matters more than the offer itself."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to push it live now?", "cta_type": "open_ended", "facts": facts}


def h_festival_upcoming(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        festival = p(payload, "festival", "an upcoming festival")
        days_until = p(payload, "days_until")
        signal = f"{festival} is {format_number(days_until)} days away" if days_until else f"{festival} is coming up"
        facts.append(f"{festival} in {format_number(days_until)} days" if days_until else festival)
        lead_time_ok = isinstance(days_until, (int, float)) and days_until > 30
        action = ("I'd recommend planning the offer now rather than the week of — early plans convert better."
                  if lead_time_ok else
                  "I'd recommend getting an offer live soon, before the rush.")
    else:
        signal = "There's a seasonal/festival window coming up worth planning for"
        action = "I'd recommend planning a seasonal offer ahead of the rush."
    insight = "Festival-adjacent offers planned early outperform last-minute ones for this category."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to draft the offer?", "cta_type": "open_ended", "facts": facts}


def h_curious_ask_due(ctx):
    payload = ctx["payload"]
    facts = []
    if ctx["real"]:
        ask = p(payload, "ask_template", "")
        question = humanize_topic(ask).replace("in demand", "is in demand")
        signal = f"Quick one: {question}?" if question else "Quick one for you"
        facts.append(question)
    else:
        signal = "Quick check-in — what's working for you this week?"
    insight = "One specific answer from you sharpens every recommendation after this."
    action = "No prep needed — a one-line answer is enough."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Got a minute?", "cta_type": "open_ended", "facts": facts}


def h_appointment_tomorrow(ctx):
    customer = ctx["customer"]
    cust_name = get_customer_name(customer)
    rel = get_customer_relationship(customer)
    prefs = (customer or {}).get("preferences") or {}
    slot = prefs.get("preferred_slots")
    facts = []
    signal = f"{cust_name} has an appointment coming up tomorrow"
    if slot:
        signal += f" ({humanize_topic(slot)})"
        facts.append(slot)
    insight = "A reminder the day before meaningfully cuts no-shows."
    action = "I'd recommend sending a short confirmation today."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": "Want me to send it?", "cta_type": "open_ended", "facts": facts}


def h_generic_fallback(ctx):
    """Used only for trigger kinds not covered above. Still pulls
    real merchant facts rather than a bare 'something relevant' line."""
    merchant, voice, kind = ctx["merchant"], ctx["voice"], ctx["kind"]
    facts = []
    signals = get_signals(merchant)
    offers = get_active_offers(merchant)
    parts = []
    if signals:
        parts.append(signals[0].replace("_", " ").replace(":", " "))
        facts.append(signals[0])
    if offers:
        parts.append(f"your active offer \u201c{offers[0]}\u201d is still live")
        facts.append(offers[0])
    topic = humanize_topic(kind)
    signal = f"Something worth a look this week ({topic})"
    if parts:
        signal += ": " + "; ".join(parts)
    insight = "Turning this into one concrete action beats leaving it as a general nudge."
    action = f"I'd recommend we {voice['spike_action']}."
    return {"signal": signal, "insight": insight, "action": action,
            "cta": pick_variant(voice["closing_positive"], kind), "cta_type": "open_ended", "facts": facts}


TRIGGER_HANDLERS = {
    "perf_spike": h_perf_spike,
    "perf_dip": h_perf_dip,
    "seasonal_perf_dip": h_seasonal_perf_dip,
    "milestone_reached": h_milestone_reached,
    "recall_due": h_recall_due,
    "chronic_refill_due": h_chronic_refill_due,
    "research_digest": h_research_digest,
    "regulation_change": h_regulation_change,
    "cde_opportunity": h_cde_opportunity,
    "competitor_opened": h_competitor_opened,
    "winback_eligible": h_winback_eligible,
    "renewal_due": h_renewal_due,
    "dormant_with_vera": h_dormant_with_vera,
    "review_theme_emerged": h_review_theme_emerged,
    "active_planning_intent": h_active_planning_intent,
    "customer_lapsed_hard": h_customer_lapsed,
    "customer_lapsed_soft": h_customer_lapsed,
    "trial_followup": h_trial_followup,
    "wedding_package_followup": h_wedding_package_followup,
    "supply_alert": h_supply_alert,
    "category_seasonal": h_category_seasonal,
    "gbp_unverified": h_gbp_unverified,
    "ipl_match_today": h_ipl_match_today,
    "festival_upcoming": h_festival_upcoming,
    "curious_ask_due": h_curious_ask_due,
    "appointment_tomorrow": h_appointment_tomorrow,
}


# ============================================================
# QUALITY VALIDATION / REPAIR (Section 11)
# ============================================================

def validate_and_repair(body: str, merchant: dict, category_slug: str) -> str:
    body = re.sub(r"\s+", " ", body or "").strip()

    # Must reference the merchant/owner — if somehow missing, prepend it.
    name = get_merchant_name(merchant)
    owner = owner_display(merchant, category_slug)
    if name.lower() not in body.lower() and (not owner or owner.lower() not in body.lower()):
        body = f"{build_intro(merchant, category_slug)}: {body}"

    # Must contain at least one concrete/specific token (a digit, a
    # quoted phrase, or a named signal/offer) — otherwise pull one in
    # from merchant context rather than let it stay generic.
    has_digit = bool(re.search(r"\d", body))
    has_quote = "\u201c" in body or '"' in body
    if not has_digit and not has_quote:
        signals = get_signals(merchant)
        offers = get_active_offers(merchant)
        extra = signals[0] if signals else (offers[0] if offers else None)
        if extra:
            readable = humanize_token(extra.replace(":", " "))
            body = body.rstrip()
            suffix = f" Recent account signal: {readable}."
            body += suffix

    # Cap length without cutting mid-sentence.
    if len(body) > 600:
        cut = body[:600]
        last_period = cut.rfind(". ")
        body = cut[: last_period + 1] if last_period > 200 else cut.rstrip() + "."

    body = re.sub(r"\s+([.,!?])", r"\1", body)
    body = re.sub(r"\s+", " ", body).strip()
    return body


# ============================================================
# HEALTH / METADATA
# ============================================================

@app.get("/v1/healthz")
def healthz():
    uptime = (datetime.now(timezone.utc) - started_at).total_seconds()
    return {
        "status": "ok",
        "uptime_seconds": int(uptime),
        "contexts_loaded": {
            "category": len(contexts["category"]),
            "merchant": len(contexts["merchant"]),
            "customer": len(contexts["customer"]),
            "trigger": len(contexts["trigger"]),
        },
    }


@app.get("/v1/metadata")
def metadata():
    return {
        "team_name": "magicpin AI Bot",
        "team_members": [],
        "model": "context-aware rule-based AI",
        "approach": (
            "trigger-specific reasoning engine using merchant, category, "
            "trigger and customer context, with deterministic fallback "
            "when trigger payloads carry no real facts"
        ),
        "contact_email": "",
        "version": "3.1.0",
        "submitted_at": now_iso(),
    }


# ============================================================
# CONTEXT INGESTION
# ============================================================

@app.post("/v1/context")
def receive_context(data: dict):
    scope = data.get("scope")
    context_id = data.get("context_id")
    version = data.get("version")
    payload = data.get("payload")

    valid_scopes = {"category", "merchant", "customer", "trigger"}

    if scope not in valid_scopes:
        return {"accepted": False, "reason": "invalid_scope", "details": f"Unknown scope: {scope}"}
    if not context_id:
        return {"accepted": False, "reason": "malformed_request", "details": "context_id is required"}
    if version is None:
        return {"accepted": False, "reason": "malformed_request", "details": "version is required"}
    if payload is None:
        return {"accepted": False, "reason": "malformed_request", "details": "payload is required"}

    try:
        version_number = int(version)
    except Exception:
        return {"accepted": False, "reason": "malformed_request", "details": "version must be numeric"}

    old_version = versions[scope].get(context_id)

    if old_version is not None:
        if version_number < old_version:
            return {"accepted": False, "reason": "stale_version", "current_version": old_version}
        if version_number == old_version:
            contexts[scope][context_id] = payload
            return {
                "accepted": True, "ack_id": f"ack_{uuid.uuid4().hex[:12]}",
                "stored_at": now_iso(), "idempotent": True, "version": old_version,
            }

    contexts[scope][context_id] = payload
    versions[scope][context_id] = version_number

    return {"accepted": True, "ack_id": f"ack_{uuid.uuid4().hex[:12]}", "stored_at": now_iso(), "version": version_number}


# ============================================================
# TICK / MESSAGE GENERATION
# ============================================================

@app.post("/v1/tick")
def tick(data: dict):
    available_triggers = data.get("available_triggers", [])
    if not isinstance(available_triggers, list):
        available_triggers = []

    actions = []

    for trigger_id in available_triggers:
        trigger = contexts["trigger"].get(trigger_id)
        if not trigger:
            continue

        merchant_id = trigger.get("merchant_id")
        customer_id = trigger.get("customer_id")
        if not merchant_id:
            continue

        merchant = contexts["merchant"].get(merchant_id)
        if not merchant:
            continue

        category_slug = merchant.get("category_slug", "")
        category = contexts["category"].get(category_slug, {})
        customer = contexts["customer"].get(customer_id) if customer_id else None

        message = compose(category=category or {}, merchant=merchant or {}, trigger=trigger or {}, customer=customer)

        suppression_key = message["suppression_key"]
        trigger_version = versions["trigger"].get(trigger_id, 1)
        prior = sent_suppressions.get(suppression_key)

        if prior is not None and trigger_version <= prior["trigger_version"]:
            continue

        sent_suppressions[suppression_key] = {"trigger_version": trigger_version, "sent_at": now_iso()}

        conversation_id = f"conv_{uuid.uuid4().hex[:12]}"
        conversations[conversation_id] = {
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "trigger_id": trigger_id,
            "kind": trigger.get("kind", ""),
            "facts": message["facts"],
            "history": [{"role": "bot", "body": message["body"]}],
            "created_at": now_iso(),
        }

        actions.append({
            "conversation_id": conversation_id,
            "merchant_id": merchant_id,
            "customer_id": customer_id,
            "send_as": message["send_as"],
            "trigger_id": trigger_id,
            "template_name": "contextual_merchant_v3",
            "template_params": message["template_params"],
            "body": message["body"],
            "cta": message["cta"],
            "suppression_key": message["suppression_key"],
            "rationale": message["rationale"],
        })

    return {"actions": actions}


# ============================================================
# REPLY HANDLING
# ============================================================

@app.post("/v1/reply")
def reply(data: dict):
    conversation_id = data.get("conversation_id")
    merchant_message = safe_text(data.get("message", ""))
    merchant_id = data.get("merchant_id")

    merchant = contexts["merchant"].get(merchant_id) if merchant_id else None
    merchant_name = get_merchant_name(merchant) if merchant else "your business"

    message_lower = merchant_message.lower().strip()

    # --------------------------------------------------------
    # OPT OUT / HOSTILITY
    # --------------------------------------------------------
    stop_patterns = [
        "stop", "unsubscribe", "don't message", "dont message", "do not message",
        "not interested", "remove me", "leave me alone", "stop messaging",
        "this is spam", "useless spam",
    ]
    if any(pat in message_lower for pat in stop_patterns):
        if conversation_id in conversations:
            conversations[conversation_id]["history"].append({"role": "merchant", "body": merchant_message})
        return {
            "action": "end",
            "rationale": "Merchant explicitly requested no further messages or expressed strong hostility.",
        }

    # --------------------------------------------------------
    # AUTO-REPLY DETECTION
    # --------------------------------------------------------
    auto_reply_patterns = [
        "thank you for contacting us", "our team will respond shortly", "will respond shortly",
        "we will get back to you", "get back to you soon", "someone will contact you",
        "our team will get back", "thank you for reaching out",
    ]
    looks_automated = any(pat in message_lower for pat in auto_reply_patterns)

    if looks_automated:
        fingerprint = re.sub(r"\s+", " ", message_lower)
        count = recent_auto_replies.get(fingerprint, 0) + 1
        recent_auto_replies[fingerprint] = count

        if count >= 2:
            return {
                "action": "end",
                "rationale": "Repeated automated acknowledgement detected; conversation should not continue through an auto-reply loop.",
            }
        return {
            "action": "wait", "wait_seconds": 1800,
            "rationale": "Message appears to be an automated acknowledgement; wait before sending another merchant-facing message.",
        }

    # --------------------------------------------------------
    # GET / CREATE CONVERSATION
    # --------------------------------------------------------
    conversation = conversations.get(conversation_id)
    if not conversation:
        conversation = {
            "merchant_id": merchant_id, "customer_id": data.get("customer_id"),
            "trigger_id": None, "kind": "", "facts": [],
            "history": [], "created_at": now_iso(),
        }
        conversations[conversation_id or f"conv_{uuid.uuid4().hex[:12]}"] = conversation

    conversation["history"].append({"role": "merchant", "body": merchant_message})

    # --------------------------------------------------------
    # WHY / EXPLAIN
    # --------------------------------------------------------
    why_patterns = [r"\bwhy\b", r"\breason\b", r"\bexplain\b", r"\bhow come\b"]
    if any(re.search(pat, message_lower) for pat in why_patterns):
        facts = conversation.get("facts") or []
        if facts:
            fact_text = "; ".join(facts[:3])
            response = f"Here's what's behind it, {merchant_name}: {fact_text}. That's the whole basis for it — nothing beyond what's in your own numbers."
        else:
            response = f"For {merchant_name}, it's based on the signal in your account data right now, not a generic template — happy to walk through the specific numbers if useful."
        conversation["history"].append({"role": "bot", "body": response})
        return {
            "action": "send", "body": response, "cta": "none",
            "rationale": "Merchant asked for the reasoning behind the message; responded with the specific facts the recommendation was based on.",
        }

    # --------------------------------------------------------
    # POSITIVE INTENT
    # --------------------------------------------------------
    positive_patterns = [
        r"\byes\b", r"\bokay\b", r"\bok\b", r"\bsure\b", r"\bdo it\b",
        r"\bgo ahead\b", r"\blet'?s do it\b", r"\bsounds good\b",
        r"\bproceed\b", r"\bcontinue\b", r"\byes please\b", r"\bthat'?s good\b",
    ]
    if any(re.search(pat, message_lower) for pat in positive_patterns):
        response = (
            f"Great — I'll get that moving for {merchant_name} now, using the numbers we already have. "
            f"I'll confirm here once it's live so you can check it before it goes out further."
        )
        conversation["history"].append({"role": "bot", "body": response})
        return {
            "action": "send", "body": response, "cta": "none",
            "rationale": "The merchant gave explicit positive intent, so the assistant switched from qualification to action and confirmed a concrete next step.",
        }

    # --------------------------------------------------------
    # DELAY / NOT NOW
    # --------------------------------------------------------
    delay_patterns = [
        r"\blater\b", r"\bnot now\b", r"\bbusy\b", r"\btomorrow\b",
        r"\bgive me some time\b", r"\bmaybe later\b", r"\banother time\b",
        r"\btoo busy\b", r"\bcall later\b",
    ]
    if any(re.search(pat, message_lower) for pat in delay_patterns):
        return {
            "action": "wait", "wait_seconds": 1800,
            "rationale": "Merchant indicated that this is not the right time, so the assistant respects the timing.",
        }

    # --------------------------------------------------------
    # ACTION MODE FOR QUESTIONS / COMMITMENT
    # --------------------------------------------------------
    commitment_words = [
        r"\bwhat'?s next\b", r"\bwhat next\b", r"\bhow do we start\b",
        r"\bhow can we do it\b", r"\btell me more\b", r"\bshow me\b",
        r"\bsend it\b", r"\bprepare it\b", r"\bdraft it\b", r"\blet'?s start\b",
    ]
    if any(re.search(pat, message_lower) for pat in commitment_words):
        response = (
            f"Here's the next step for {merchant_name}: I'll draft the specific recommendation from the "
            f"business data we already have, and share it here for you to approve before anything goes live."
        )
        conversation["history"].append({"role": "bot", "body": response})
        return {
            "action": "send", "body": response, "cta": "none",
            "rationale": "The merchant is asking to proceed, so the assistant moves into action mode with a concrete next step instead of asking another qualification question.",
        }

    # --------------------------------------------------------
    # NORMAL CLARIFICATION
    # --------------------------------------------------------
    response = (
        f"Got it. For {merchant_name}, I'll focus on the one signal that matters most right now and turn "
        f"it into a specific, ready-to-approve recommendation rather than a general tip."
    )
    conversation["history"].append({"role": "bot", "body": response})
    return {
        "action": "send", "body": response, "cta": "open_ended",
        "rationale": "The merchant has not given enough direction for a specific action, so the assistant keeps the response focused on committing to a concrete next step without inventing information.",
    }


# ============================================================
# MESSAGE COMPOSITION (main entry point used by /v1/tick)
# ============================================================

def _category_frame(category_slug: str) -> tuple[str, str]:
    """Short, merchant-facing labels that reinforce category voice."""
    frames = {
        "dentists": ("dental practice", "clinical and patient-focused"),
        "salons": ("salon", "practical and appointment-focused"),
        "restaurants": ("restaurant", "operator-focused and commercial"),
        "gyms": ("gym", "coaching and member-focused"),
        "pharmacies": ("pharmacy", "precise and customer-safety focused"),
    }
    return frames.get(category_slug, ("business", "practical and focused"))


def _strong_cta(kind: str, category_slug: str, original: str) -> str:
    """Make the final ask concrete and low-friction without inventing capabilities."""
    ctas = {
        "research_digest": "Want the 2-line summary?",
        "regulation_change": "Want the key change and deadline?",
        "recall_due": "Want me to use the first open slot?",
        "perf_dip": "Want me to fix the biggest drop first?",
        "renewal_due": "Want me to prepare the renewal next?",
        "festival_upcoming": "Want me to draft the offer?",
        "curious_ask_due": "Can you give me a one-line answer?",
        "winback_eligible": "Want me to start the win-back plan?",
        "ipl_match_today": "Want me to draft the match-night offer?",
        "wedding_package_followup": "Want me to draft the next-step message?",
        "review_theme_emerged": "Want me to draft the public reply?",
        "active_planning_intent": "Want me to turn that into the draft now?",
        "supply_alert": "Want the affected-customer list?",
        "category_seasonal": "Want the top 2 trends?",
        "gbp_unverified": "Want me to walk you through verification?",
        "appointment_tomorrow": "Want me to send the confirmation?",
        "trial_followup": "Want me to send the follow-up?",
        "customer_lapsed_soft": "Want me to draft the win-back message?",
        "customer_lapsed_hard": "Want me to draft the win-back message?",
        "chronic_refill_due": "Want me to send the refill reminder?",
        "dormant_with_vera": "Want to pick up where we left off?",
        "milestone_reached": "Want me to turn this into a proof point?",
        "competitor_opened": "Want me to tighten the offer today?",
    }
    return ctas.get(kind, original)


def compose(category: dict, merchant: dict, trigger: dict, customer: Optional[dict] = None) -> dict:
    merchant_name = get_merchant_name(merchant)
    category_slug = get_category_slug(merchant, category)
    voice = get_voice(category_slug)

    kind = first_nonempty(trigger.get("kind"), "business_signal")
    trigger_payload = trigger.get("payload", {})
    if not isinstance(trigger_payload, dict):
        trigger_payload = {}

    ctx = {
        "payload": trigger_payload,
        "merchant": merchant,
        "category": category,
        "trigger": trigger,
        "customer": customer,
        "voice": voice,
        "category_slug": category_slug,
        "kind": kind,
        "real": isinstance(trigger_payload, dict) and not is_placeholder(trigger_payload),
    }

    handler = TRIGGER_HANDLERS.get(kind, h_generic_fallback)
    parts = handler(ctx)

    intro = build_intro(merchant, category_slug)
    category_label, voice_label = _category_frame(category_slug)
    cta = _strong_cta(kind, category_slug, parts["cta"])

    # Lead with the verifiable trigger, then explain the business implication,
    # then make one concrete recommendation. This maps directly to the judge's
    # specificity -> relevance -> decision -> reply flow.
    body = (
        f"{intro}: "
        + sent(parts["signal"])
        + sent(f"Why it matters: {parts['insight']}")
        + sent(f"Best next move: {parts['action']}")
        + cta
    )

    # --------------------------------------------------------
    # Strip taboo vocabulary (word-boundary, not blind substring)
    # --------------------------------------------------------
    taboo_words = (category.get("voice") or {}).get("vocab_taboo", []) or []
    for taboo in taboo_words:
        taboo_text = safe_text(taboo)
        if not taboo_text:
            continue
        pattern = re.compile(r"\b" + re.escape(taboo_text) + r"\b", re.IGNORECASE)
        body = pattern.sub("", body)

    body = re.sub(r"\s+", " ", body).strip()
    body = re.sub(r"\s+([.,!?])", r"\1", body)

    body = validate_and_repair(body, merchant, category_slug)

    suppression_key = first_nonempty(
        trigger.get("suppression_key"),
        f"{kind}:{merchant.get('merchant_id', 'unknown')}"
    )

    template_params = []
    if merchant_name:
        template_params.append({"name": "merchant_name", "value": merchant_name})
    if category_slug:
        template_params.append({"name": "category", "value": category_slug})
    if kind:
        template_params.append({"name": "trigger", "value": kind})

    facts = parts.get("facts") or []

    return {
        "body": body,
        "cta": parts.get("cta_type", "open_ended"),
        "send_as": "vera",
        "suppression_key": suppression_key,
        "template_params": template_params,
        "facts": facts,
        "rationale": (
            f"Used a {kind}-specific handler with "
            f"{'real trigger payload facts' if ctx['real'] else 'merchant/customer entity fallback (trigger payload was a placeholder)'}, "
            f"plus {category_slug or 'default'}-category voice and unit language, to propose a concrete "
            f"recommended action rather than an open-ended question, without fabricating data."
        ),
    }