import re
from typing import Iterable, Optional

DATASET_ALLERGENS = (
    "dairy",
    "egg",
    "gluten",
    "peanut",
    "shellfish",
    "soy",
    "tree_nut",
)

# Authoritative mapping from common food expressions to dataset allergen categories.
# Categories remain distinct (e.g. badam -> tree_nut, peanuts -> peanut, milk/paneer -> dairy).
# Generic "nuts" maps to both peanut and tree_nut for safety.
ALLERGEN_SYNONYMS: dict[str, tuple[str, ...]] = {
    # Tree nuts
    "tree_nut": ("tree_nut",),
    "tree nut": ("tree_nut",),
    "tree nuts": ("tree_nut",),
    "treenut": ("tree_nut",),
    "treenuts": ("tree_nut",),
    "badam": ("tree_nut",),
    "almond": ("tree_nut",),
    "almonds": ("tree_nut",),
    "cashew": ("tree_nut",),
    "cashews": ("tree_nut",),
    "kaju": ("tree_nut",),
    "pistachio": ("tree_nut",),
    "pistachios": ("tree_nut",),
    "pista": ("tree_nut",),
    "walnut": ("tree_nut",),
    "walnuts": ("tree_nut",),
    "akhrot": ("tree_nut",),
    "hazelnut": ("tree_nut",),
    "hazelnuts": ("tree_nut",),
    "pecan": ("tree_nut",),
    "pecans": ("tree_nut",),
    "macadamia": ("tree_nut",),
    "brazil nut": ("tree_nut",),
    "brazil nuts": ("tree_nut",),
    "pine nut": ("tree_nut",),
    "pine nuts": ("tree_nut",),
    # Peanuts
    "peanut": ("peanut",),
    "peanuts": ("peanut",),
    "groundnut": ("peanut",),
    "groundnuts": ("peanut",),
    "moongphali": ("peanut",),
    "mungfali": ("peanut",),
    "singdana": ("peanut",),
    # Generic nuts -> both nut categories in dataset taxonomy
    "nut": ("peanut", "tree_nut"),
    "nuts": ("peanut", "tree_nut"),
    "all nuts": ("peanut", "tree_nut"),
    "dry fruit": ("tree_nut",),
    "dry fruits": ("tree_nut",),
    # Dairy
    "dairy": ("dairy",),
    "milk": ("dairy",),
    "paneer": ("dairy",),
    "cheese": ("dairy",),
    "butter": ("dairy",),
    "ghee": ("dairy",),
    "curd": ("dairy",),
    "dahi": ("dairy",),
    "yogurt": ("dairy",),
    "yoghurt": ("dairy",),
    "cream": ("dairy",),
    "malai": ("dairy",),
    "lactose": ("dairy",),
    "doodh": ("dairy",),
    "whey": ("dairy",),
    "casein": ("dairy",),
    # Soy
    "soy": ("soy",),
    "soya": ("soy",),
    "soybean": ("soy",),
    "soybeans": ("soy",),
    "soya bean": ("soy",),
    "soya beans": ("soy",),
    "soy sauce": ("soy",),
    "tofu": ("soy",),
    "edamame": ("soy",),
    # Gluten
    "gluten": ("gluten",),
    "wheat": ("gluten",),
    "maida": ("gluten",),
    "atta": ("gluten",),
    "barley": ("gluten",),
    "rye": ("gluten",),
    # Egg
    "egg": ("egg",),
    "eggs": ("egg",),
    "anda": ("egg",),
    "omelette": ("egg",),
    "omelet": ("egg",),
    # Shellfish
    "shellfish": ("shellfish",),
    "prawn": ("shellfish",),
    "prawns": ("shellfish",),
    "shrimp": ("shellfish",),
    "shrimps": ("shellfish",),
    "crab": ("shellfish",),
    "crabs": ("shellfish",),
    "lobster": ("shellfish",),
    "lobsters": ("shellfish",),
    "mussel": ("shellfish",),
    "mussels": ("shellfish",),
    "oyster": ("shellfish",),
    "oysters": ("shellfish",),
    "clam": ("shellfish",),
    "clams": ("shellfish",),
    "scallop": ("shellfish",),
    "scallops": ("shellfish",),
}

CITY_ALIASES: dict[str, str] = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "chennai": "Chennai",
    "madras": "Chennai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "ncr": "Delhi",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "pune": "Pune",
    "poona": "Pune",
}

KNOWN_CITIES: tuple[str, ...] = (
    "Bengaluru",
    "Chennai",
    "Delhi",
    "Hyderabad",
    "Mumbai",
    "Pune",
)

_SORTED_SYNONYMS = sorted(ALLERGEN_SYNONYMS.keys(), key=len, reverse=True)
_SORTED_CITY_ALIASES = sorted(CITY_ALIASES.keys(), key=len, reverse=True)

_ALLERGY_QUESTION_PATTERNS = (
    r"\ballerg(?:y|ies|en|ens|ic)\b",
    r"\bavoid\b",
    r"\bingredients?\b.{0,40}\b(?:avoid|exclude|skip|no)\b",
    r"\bany restrictions?\b",
    r"\bdietary restrictions?\b",
    r"\bsensitivit(?:y|ies)\b",
    r"\bintoleran(?:t|ce)\b",
)

_NO_ALLERGY_REPLY_RE = re.compile(
    r"^\s*(?:no|none|nope|nah|nothing|nil|n/?a|no allergies|no allergen[s]?|not really|all good|i'?m good|no restrictions?)[.! ]*$",
    re.IGNORECASE,
)

_AVOIDANCE_CONTEXT_PATTERNS = (
    r"\ballerg(?:y|ic|ies)\b",
    r"\bavoid(?:ing)?\b",
    r"\bno\s+",
    r"\bwithout\s+",
    r"\bexclude\b",
    r"\bskip\b",
    r"\bhold\s+the\b",
    r"\bcan'?t\s+(?:have|eat|consume|take)\b",
    r"\bcannot\s+(?:have|eat|consume|take)\b",
    r"\bdon'?t\s+(?:want|eat|like|take|include)\b",
    r"\bdo\s+not\s+(?:want|eat|like|take|include)\b",
    r"\bintoleran(?:t|ce)\b",
    r"\b-free\b",
    r"\bfree\b",
)


def normalize_allergen(raw_value: str) -> set[str]:
    """Map a single allergen expression to canonical dataset allergen category/categories."""
    if not raw_value:
        return set()
    cleaned = re.sub(r"[\s-]+", " ", str(raw_value).lower().strip())
    if cleaned in ALLERGEN_SYNONYMS:
        return set(ALLERGEN_SYNONYMS[cleaned])
    underscored = cleaned.replace(" ", "_")
    if underscored in ALLERGEN_SYNONYMS:
        return set(ALLERGEN_SYNONYMS[underscored])
    if underscored in DATASET_ALLERGENS:
        return {underscored}
    return {underscored} if underscored else set()


def normalize_allergens(values: Optional[Iterable[str]]) -> list[str]:
    """Normalize a list of allergen values into sorted canonical dataset categories."""
    if not values:
        return []
    result: set[str] = set()
    for item in values:
        if not item:
            continue
        result.update(normalize_allergen(str(item)))
    return sorted(result)


def assistant_asked_about_allergens(assistant_message: str) -> bool:
    """Return True when the assistant's previous message asked about allergies or avoidances."""
    if not assistant_message:
        return False
    lower = assistant_message.lower()
    return any(re.search(pattern, lower) for pattern in _ALLERGY_QUESTION_PATTERNS)


def _match_synonyms_in_text(text: str) -> list[str]:
    """Find canonical allergen categories referenced anywhere in `text`."""
    lower = re.sub(r"\s+", " ", (text or "").lower().strip())
    matched: set[str] = set()
    consumed_spans: list[tuple[int, int]] = []

    for phrase in _SORTED_SYNONYMS:
        pattern = r"(?<![a-z])" + re.escape(phrase) + r"(?![a-z])"
        for m in re.finditer(pattern, lower):
            span = m.span()
            if any(not (span[1] <= s or span[0] >= e) for s, e in consumed_spans):
                continue
            matched.update(ALLERGEN_SYNONYMS[phrase])
            consumed_spans.append(span)

    return sorted(matched)


def extract_allergens_from_text(
    text: str,
    *,
    is_allergen_reply: bool = False,
) -> list[str]:
    """
    Extract canonical allergen restrictions from a user message.

    When `is_allergen_reply=True` (the user is directly answering an allergy question),
    standalone terms like "badam" or "nuts" are extracted.
    Otherwise, only terms in an explicit avoidance/allergy context are extracted so
    positive requests like "I want paneer biryani" do not falsely block dairy.
    """
    if not text or not text.strip():
        return []

    if _NO_ALLERGY_REPLY_RE.fullmatch(text.strip()):
        return []

    if is_allergen_reply:
        return _match_synonyms_in_text(text)

    lower = text.lower()
    found: set[str] = set()

    # Check explicit "-free" / "free" forms like "dairy-free", "peanut free", "gluten free".
    for phrase in _SORTED_SYNONYMS:
        if re.search(rf"(?<![a-z]){re.escape(phrase)}[\s-]+free\b", lower):
            found.update(ALLERGEN_SYNONYMS[phrase])

    # Split into clauses on sentence/conjunction boundaries and inspect avoidance clauses.
    clauses = re.split(r"[.!?;]+|\b(?:but|and also|though|however)\b", lower)
    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue
        if any(re.search(pattern, clause) for pattern in _AVOIDANCE_CONTEXT_PATTERNS):
            found.update(_match_synonyms_in_text(clause))

    return sorted(found)


def extract_session_allergens(
    user_allergens: Optional[Iterable[str]],
    conversation_history: Optional[list[dict]],
    current_user_message: str,
) -> list[str]:
    """
    Combine normalized saved user allergens with any allergens mentioned as
    restrictions across the current conversation history and latest message.
    """
    combined: set[str] = set(normalize_allergens(user_allergens))
    history = conversation_history or []

    last_assistant_content = ""
    for msg in history:
        role = msg.get("role")
        content = msg.get("content") or ""
        if role == "assistant":
            last_assistant_content = content
        elif role == "user":
            is_reply = assistant_asked_about_allergens(last_assistant_content)
            combined.update(
                extract_allergens_from_text(content, is_allergen_reply=is_reply)
            )
            last_assistant_content = ""

    is_current_reply = assistant_asked_about_allergens(last_assistant_content)
    combined.update(
        extract_allergens_from_text(
            current_user_message,
            is_allergen_reply=is_current_reply,
        )
    )
    return sorted(combined)


def _find_city_in_text(text: str) -> Optional[str]:
    """Return the canonical dataset city name mentioned in `text`, if any."""
    if not text:
        return None
    lower = text.lower()
    best_match: Optional[tuple[int, str]] = None
    for alias in _SORTED_CITY_ALIASES:
        pattern = r"(?<![a-z])" + re.escape(alias) + r"(?![a-z])"
        matches = list(re.finditer(pattern, lower))
        if matches:
            last_pos = matches[-1].start()
            if best_match is None or last_pos > best_match[0]:
                best_match = (last_pos, CITY_ALIASES[alias])
    return best_match[1] if best_match else None


def extract_explicit_city(
    current_user_message: str,
    conversation_history: Optional[list[dict]] = None,
) -> Optional[str]:
    """
    Find the most recently explicitly requested dataset city across the current
    user message and conversation history. Returns None if no city was specified.
    """
    city = _find_city_in_text(current_user_message)
    if city:
        return city

    for msg in reversed(conversation_history or []):
        if msg.get("role") != "user":
            continue
        city = _find_city_in_text(msg.get("content") or "")
        if city:
            return city

    return None


DIET_STRICTNESS: dict[str, int] = {
    "nonveg": 0,
    "eggetarian": 1,
    "veg": 2,
    "jain": 3,
}

_USER_JAIN_REQUEST_RE = re.compile(r"\bjain\b", re.IGNORECASE)
_USER_VEG_REQUEST_RE = re.compile(r"\b(?:veg|vegetarian|pure\s+veg)\b", re.IGNORECASE)
_NONVEG_CONTEXT_RE = re.compile(
    r"\b(?:non[-\s]?veg(?:etarian)?|not\s+(?:for\s+)?veg(?:etarian)?s?|meat|chicken|mutton|prawn|fish|seafood)\b",
    re.IGNORECASE,
)

# Phrases indicating the assistant flipped diet intent or recommended non-veg/seafood items.
_INTENT_REVERSAL_RE = re.compile(
    r"\b(?:not\s+for\s+vegetarians?|non[-\s]?vegetarian|non[-\s]?veg(?:etarian)?\s+(?:dish|dishes|food|option|options|item|items|menu|pick|picks|meal))\b",
    re.IGNORECASE,
)
_NONVEG_DISH_TERM_RE = re.compile(
    r"\b(?:chicken|mutton|beef|pork|lamb|keema|bacon|ham|turkey|duck|"
    r"fish|prawn|prawns|shrimp|crab|lobster|salmon|tuna|squid|calamari|"
    r"mussel|mussels|oyster|oysters|clam|clams|scallop|scallops|"
    r"egg\s+(?:curry|biryani|fried\s+rice|roll|bhurji|noodles|masala|puff)|omelette|omelet|"
    r"seafood\s+(?:dish|dishes|curry|platter|fried\s+rice|noodles|biryani|special|option|options|item|items))\b",
    re.IGNORECASE,
)
_NONVEG_LINE_NEGATION_RE = re.compile(
    r"\b(?:no\s+(?:non[-\s]?veg|meat|chicken|mutton|fish|prawn|seafood|egg)|"
    r"without\s+(?:non[-\s]?veg|meat|chicken|mutton|fish|prawn|seafood|egg)|"
    r"excluding\s+(?:non[-\s]?veg|meat|chicken|mutton|fish|prawn|seafood|egg)|"
    r"avoid(?:ing)?\s+(?:non[-\s]?veg|meat|chicken|mutton|fish|prawn|seafood|egg)|"
    r"free\s+of\s+(?:non[-\s]?veg|meat|chicken|mutton|fish|prawn|seafood|egg)|"
    r"do(?:es)?\s+not\s+(?:include|contain|recommend|serve)\s+(?:non[-\s]?veg|meat|chicken|mutton|fish|prawn|seafood|egg))\b",
    re.IGNORECASE,
)


def extract_effective_diet(
    profile_diet: Optional[str],
    conversation_history: Optional[list[dict]],
    current_user_message: str,
) -> str:
    """
    Compute the authoritative effective diet for this turn.

    - The authenticated profile diet is always the authoritative floor and can
      NEVER be weakened (e.g. 'veg' cannot become 'nonveg' via chat or LLM text).
    - Only USER messages (never assistant messages) can narrow the diet further
      (e.g. a 'nonveg' profile explicitly asking for 'vegetarian' or 'jain').
    """
    base = (profile_diet or "veg").lower().strip()
    if base not in DIET_STRICTNESS:
        base = "veg"
    strictest = base

    user_texts = [
        (msg.get("content") or "")
        for msg in (conversation_history or [])
        if msg.get("role") == "user"
    ]
    user_texts.append(current_user_message or "")

    for text in user_texts:
        # Ignore clauses that mention non-veg / "not vegetarian" so they never trigger veg.
        if _USER_JAIN_REQUEST_RE.search(text) and not re.search(r"\b(?:no|not|without|non[-\s]?)\s+jain\b", text, re.IGNORECASE):
            if DIET_STRICTNESS["jain"] > DIET_STRICTNESS[strictest]:
                strictest = "jain"
        elif _USER_VEG_REQUEST_RE.search(text) and not _NONVEG_CONTEXT_RE.search(text):
            if DIET_STRICTNESS["veg"] > DIET_STRICTNESS[strictest]:
                strictest = "veg"

    return strictest


def dish_dict_satisfies_diet(dish: dict, effective_diet: str) -> bool:
    """Check whether a menu dish dict with veg_type satisfies effective_diet."""
    if not isinstance(dish, dict) or "veg_type" not in dish or dish.get("veg_type") is None:
        return True
    diet = (effective_diet or "veg").lower().strip()
    veg_type = str(dish.get("veg_type") or "").lower().strip()
    if diet == "veg":
        return veg_type == "veg"
    if diet == "jain":
        return veg_type == "veg" and bool(dish.get("jain_friendly", False))
    if diet == "eggetarian":
        return veg_type in ("veg", "egg")
    if diet == "nonveg":
        return veg_type in ("veg", "egg", "nonveg")
    return False


def contains_nonveg_intent_or_dish_claim(
    text: str,
    effective_diet: str,
) -> bool:
    """
    Return True if assistant text reverses vegetarian intent (e.g. 'not for
    vegetarians') or recommends non-veg/seafood dishes to a veg/jain user.
    """
    diet = (effective_diet or "veg").lower().strip()
    if diet not in ("veg", "jain"):
        return False
    if not text:
        return False

    for line in text.splitlines():
        ll = line.lower().strip()
        if not ll:
            continue
        if _INTENT_REVERSAL_RE.search(ll):
            return True
        if _NONVEG_DISH_TERM_RE.search(ll):
            if _NONVEG_LINE_NEGATION_RE.search(ll):
                continue
            # Allow factual restaurant cuisine label like "(Seafood restaurant, 6 veg dishes)".
            if re.search(r"\bseafood\s+restaurant\b", ll) and not re.search(
                r"\b(?:chicken|mutton|beef|pork|lamb|fish|prawn|prawns|shrimp|crab|lobster|salmon|tuna)\b",
                ll,
            ):
                continue
            return True
    return False


def has_known_allergen_data(allergens) -> bool:
    """Return True only when allergen metadata is an explicit collection (not None/missing)."""
    return isinstance(allergens, (list, tuple, set))


def format_allergen_status(
    allergens,
    restricted_allergens: Optional[Iterable[str]] = None,
) -> str:
    """Format allergen metadata truthfully without claiming unknown data is safe."""
    if not has_known_allergen_data(allergens):
        restricted = normalize_allergens(restricted_allergens)
        if restricted:
            return f"allergens: unknown (not verified {', '.join(restricted)}-free)"
        return "allergens: unknown (not verified allergen-free)"
    norm = normalize_allergens(allergens)
    if norm:
        return f"listed allergens: {', '.join(norm)}"
    return "listed allergens: none"


def is_dish_allowed(dish, user, extra_allergens: Optional[Iterable[str]] = None):
    """
    Check whether a dish satisfies the user's diet
    and allergen preferences (including optional session allergens).
    Fail closed when allergen restrictions are active and dish allergen data is missing.
    """

    diet = user.diet.lower().strip()
    veg_type = dish.veg_type.lower().strip()

    # Dietary restrictions
    if diet == "veg" and veg_type != "veg":
        return False

    if diet == "jain":
        if veg_type != "veg" or not dish.jain_friendly:
            return False

    if diet == "eggetarian":
        if veg_type not in ["veg", "egg"]:
            return False

    if diet == "nonveg":
        if veg_type not in ["veg", "egg", "nonveg"]:
            return False

    # Allergen restrictions (normalized against dataset taxonomy)
    user_allergens = set(normalize_allergens(user.allergens))
    if extra_allergens:
        user_allergens.update(normalize_allergens(extra_allergens))

    if user_allergens:
        if not has_known_allergen_data(dish.allergens):
            return False
        dish_allergens = set(normalize_allergens(dish.allergens))
        if user_allergens.intersection(dish_allergens):
            return False

    return True


def validate_dish(dish, user, extra_allergens: Optional[Iterable[str]] = None):
    """
    Raise an error if the dish violates user preferences.
    """

    if not is_dish_allowed(dish, user, extra_allergens=extra_allergens):
        raise ValueError(
            f"{dish.name} does not satisfy your dietary "
            "or allergen restrictions."
        )


# ==================================================
# AUTHORITATIVE MENU VARIANT & PRICE VALIDATION
# ==================================================

_VARIANT_SUFFIX_RE = re.compile(r"^(.*?)\s*\(([^)]+)\)\s*$")
_KNOWN_VARIANTS = ("regular", "combo", "large", "special", "coastal")
_REQUESTED_VARIANT_PATTERNS = tuple(
    (variant, re.compile(rf"(?<![a-z]){re.escape(variant)}(?![a-z])", re.IGNORECASE))
    for variant in _KNOWN_VARIANTS
)
_EXPLICIT_PRICE_RE = re.compile(r"(?:₹|rs\.?|inr)\s*(\d+(?:\.\d+)?)", re.IGNORECASE)
_EXPLICIT_DISH_ID_RE = re.compile(r"\b(D\d{3,6})\b", re.IGNORECASE)

SPICY_MIN_LEVEL = 3

_REQUESTED_MAX_PRICE_RE = re.compile(
    r"(?:\b(?:under|below|within|upto|up\s+to|max|maximum|less\s+than|at\s+most|budget(?:\s+of|\s+is)?)\s*|<=\s*|≤\s*)"
    r"(?:₹|rs\.?|inr)?\s*(\d[\d,]*(?:\.\d+)?)"
    r"(?!\s*(?:min|mins|minute|minutes|hr|hrs|hour|hours|sec|secs|second|seconds|km|m\b|items?|dishes?|plates?|qty))",
    re.IGNORECASE,
)

_SPICY_NEGATION_RE = re.compile(
    r"\b(?:not\s+spicy|no\s+spicy|non[- ]?spicy|without\s+spice|mild|less\s+spicy|low\s+spice)\b",
    re.IGNORECASE,
)

_SPICY_REQUEST_RE = re.compile(
    r"\b(?:spicy|fiery|hot\s+and\s+spicy|extra\s+spicy|high\s+spice)\b",
    re.IGNORECASE,
)


def extract_requested_max_price(text: str) -> Optional[int]:
    """Extract an explicit numeric per-dish/order budget ceiling (e.g. 'under ₹300')."""
    if not text:
        return None
    matches = _REQUESTED_MAX_PRICE_RE.findall(text)
    if not matches:
        return None
    for raw in reversed(matches):
        try:
            val = int(round(float(raw.replace(",", ""))))
        except ValueError:
            continue
        if val > 0:
            return val
    return None


_EXPLICIT_DISH_LISTING_RE = re.compile(
    r"\b(?:available\s+(?:dishes|items|options)|"
    r"(?:show|list|find|get|display|recommend|suggest|what|which|give)\b.{0,45}\b(?:dish|dishes|menu\s+items?|food\s+items?)|"
    r"dishes?\s+(?:available|under|below|within|with|without|from)|"
    r"menu\s+items?\s+(?:available|under|below|within))\b",
    re.IGNORECASE,
)
_RESTAURANTS_ONLY_RE = re.compile(
    r"\b(?:only\s+restaurants?|just\s+restaurants?|list\s+(?:of\s+)?restaurants?|find\s+[^.,;]*\brestaurants?\b)\b",
    re.IGNORECASE,
)


def is_spicy_requested(text: str) -> bool:
    """Return True when the user explicitly requests spicy food (and does not negate it)."""
    if not text:
        return False
    if _SPICY_NEGATION_RE.search(text):
        return False
    return bool(_SPICY_REQUEST_RE.search(text))


def is_dish_listing_request(text: str) -> bool:
    """Return True when the user asks to browse or list actual dishes, not just restaurants."""
    if not text or not text.strip():
        return False
    if _EXPLICIT_DISH_LISTING_RE.search(text):
        return True
    if _RESTAURANTS_ONLY_RE.search(text):
        return False
    if extract_requested_max_price(text) is not None or is_spicy_requested(text):
        return True
    return False


def parse_dish_base_and_variant(dish_name: str) -> tuple[str, Optional[str]]:
    """Split a DB dish name like 'Mysore Masala Dosa (Combo)' into ('Mysore Masala Dosa', 'combo')."""
    raw = (dish_name or "").strip()
    match = _VARIANT_SUFFIX_RE.match(raw)
    if match:
        return match.group(1).strip(), match.group(2).strip().lower()
    return raw, None


def find_duplicate_dish_names(menu_items: Iterable[dict]) -> dict[str, list[dict]]:
    """Return mapping of dish_name -> list of entries for names appearing more than once."""
    grouped: dict[str, list[dict]] = {}
    for item in menu_items:
        name = str(item.get("name") or "").strip()
        if not name:
            continue
        grouped.setdefault(name, []).append(item)

    duplicates: dict[str, list[dict]] = {}
    for name, entries in grouped.items():
        if len(entries) > 1:
            duplicates[name] = [
                {
                    "id": entry.get("id"),
                    "name": entry.get("name"),
                    "price": entry.get("price"),
                    "prep_minutes": entry.get("prep_minutes"),
                    "rating": entry.get("rating"),
                }
                for entry in entries
            ]
    return duplicates


def _format_dish_option(dish) -> str:
    return (
        f"{dish.id}: {dish.name} — ₹{dish.price}"
        f" ({dish.prep_minutes} min, ★{dish.rating})"
    )


def extract_requested_variants(text: str) -> list[str]:
    """Extract explicitly mentioned menu variant labels from a user message."""
    if not text:
        return []
    found: list[str] = []
    for variant, pattern in _REQUESTED_VARIANT_PATTERNS:
        if pattern.search(text):
            found.append(variant)
    return found


def extract_explicit_prices(text: str) -> list[int]:
    """Extract explicitly stated rupee prices from a message (e.g. '₹341', 'Rs. 272')."""
    if not text:
        return []
    prices: list[int] = []
    for raw in _EXPLICIT_PRICE_RE.findall(text):
        try:
            prices.append(int(round(float(raw))))
        except ValueError:
            continue
    return prices


def extract_explicit_dish_ids(text: str) -> list[str]:
    """Extract explicit dish IDs (e.g. 'D0438') mentioned in a user message."""
    if not text:
        return []
    return [m.upper() for m in _EXPLICIT_DISH_ID_RE.findall(text)]


def _extract_claimed_variant_price(
    assistant_message: str,
    variant: str,
) -> Optional[int]:
    """If the previous assistant reply mapped `variant` to a rupee price, return it."""
    if not assistant_message or not variant:
        return None
    for line in assistant_message.splitlines():
        if re.search(rf"(?<![a-z]){re.escape(variant)}(?![a-z])", line, re.IGNORECASE):
            prices = extract_explicit_prices(line)
            if len(prices) == 1:
                return prices[0]
    return None


def validate_dish_selection_against_menu(
    dish,
    restaurant_dishes: Iterable,
    user,
    current_user_message: str,
    conversation_history: Optional[list[dict]] = None,
    extra_allergens: Optional[Iterable[str]] = None,
) -> None:
    """
    Validate that the LLM's chosen `dish_id` actually matches the user's requested
    variant/price and is unambiguous when duplicate DB names carry different prices.

    Raises ValueError with exact available DB dish IDs and prices when rejected.
    """
    eligible = [
        d for d in restaurant_dishes
        if is_dish_allowed(d, user, extra_allergens=extra_allergens)
    ]
    dish_base, dish_variant = parse_dish_base_and_variant(dish.name)
    dish_base_lower = dish_base.lower()

    same_base = [
        d for d in eligible
        if parse_dish_base_and_variant(d.name)[0].lower() == dish_base_lower
    ]
    same_name = [d for d in eligible if d.name == dish.name]

    msg = current_user_message or ""
    explicit_ids = extract_explicit_dish_ids(msg)
    explicit_prices = extract_explicit_prices(msg)
    requested_variants = extract_requested_variants(msg)

    # 0. If the user explicitly named a dish ID (e.g. 'D0438'), never let the
    # model swap it for a different dish record.
    if explicit_ids and dish.id.upper() not in explicit_ids:
        matched_ids = [d for d in eligible if d.id.upper() in explicit_ids]
        if matched_ids:
            opts = "; ".join(_format_dish_option(d) for d in matched_ids)
            raise ValueError(
                f"Dish ID mismatch: user requested {', '.join(explicit_ids)}, "
                f"not '{dish.id}' ({dish.name}, ₹{dish.price}). "
                f"Use the exact matching record: {opts}."
            )

    # 1. If the user explicitly named a variant (e.g. 'Regular', 'Combo', 'Large'),
    # verify that the selected dish record actually carries that variant.
    if requested_variants and not explicit_ids:
        # Match against the chosen dish's variant suffix first.
        if dish_variant not in requested_variants:
            matching_real = [
                d for d in same_base
                if parse_dish_base_and_variant(d.name)[1] in requested_variants
            ]
            if matching_real:
                opts = "; ".join(_format_dish_option(d) for d in matching_real)
                raise ValueError(
                    f"Variant mismatch: '{dish.id}' is '{dish.name}' (₹{dish.price}), "
                    f"not {', '.join(v.title() for v in requested_variants)}. "
                    f"Actual matching menu items: {opts}."
                )
            req_label = "/".join(v.title() for v in requested_variants)
            available_pool = same_base or eligible
            opts = "; ".join(_format_dish_option(d) for d in available_pool)
            raise ValueError(
                f"The '{req_label}' variant for '{dish_base}' does not exist in the menu. "
                f"Please explain that it is unavailable and offer these actual menu items: {opts}."
            )

    # 2. If the user explicitly stated a price (e.g. 'Combo ₹341') that does not
    # match the selected DB record's price, reject and surface exact matches.
    if explicit_prices and dish.price not in explicit_prices and not explicit_ids:
        matching_price = [
            d for d in (same_name or same_base)
            if d.price in explicit_prices
        ]
        if matching_price:
            opts = "; ".join(_format_dish_option(d) for d in matching_price)
            raise ValueError(
                f"Price mismatch: '{dish.id}' ({dish.name}) is ₹{dish.price}, "
                f"not ₹{explicit_prices[0]}. Matching menu items at that price: {opts}."
            )
        pool = same_name or same_base
        if pool:
            opts = "; ".join(_format_dish_option(d) for d in pool)
            raise ValueError(
                f"Price mismatch: no '{dish.name}' record is priced at ₹{explicit_prices[0]}. "
                f"Actual available menu items: {opts}."
            )

    # 3. Check if the previous assistant message quoted a different price for the
    # variant the user selected (prevents e.g. quoting Combo ₹341 then adding D0437 ₹272).
    if not explicit_ids and not explicit_prices and requested_variants and conversation_history:
        last_assistant = next(
            (
                m.get("content") or ""
                for m in reversed(conversation_history)
                if m.get("role") == "assistant"
            ),
            "",
        )
        for variant in requested_variants:
            claimed_price = _extract_claimed_variant_price(last_assistant, variant)
            if claimed_price is not None and claimed_price != dish.price:
                matching_claimed = [
                    d for d in same_name
                    if d.price == claimed_price
                ]
                opts = "; ".join(
                    _format_dish_option(d) for d in (matching_claimed or same_name)
                )
                raise ValueError(
                    f"Price mismatch: the previous message mentioned ₹{claimed_price} for "
                    f"{variant.title()}, but '{dish.id}' ({dish.name}) is ₹{dish.price} in the database. "
                    f"Please clarify with the user using exact dish IDs and database prices: {opts}."
                )

    # 4. If multiple DB rows share the exact same dish name with different prices,
    # require explicit disambiguation (dish_id or price) instead of silently picking one.
    distinct_prices = sorted({d.price for d in same_name})
    if len(same_name) > 1 and len(distinct_prices) > 1 and not explicit_ids and not explicit_prices:
        opts = "; ".join(
            _format_dish_option(d)
            for d in sorted(same_name, key=lambda x: (x.price, x.id))
        )
        raise ValueError(
            f"Multiple menu entries are named '{dish.name}' with different prices "
            f"({', '.join(f'₹{p}' for p in distinct_prices)}). "
            f"Do not guess — ask the user to confirm the exact dish ID and price: {opts}."
        )
