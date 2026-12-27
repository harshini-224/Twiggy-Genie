import json
import subprocess
import tempfile
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_JS_PATH = REPO_ROOT / "frontend" / "app.js"
STYLE_CSS_PATH = REPO_ROOT / "frontend" / "style.css"


_NODE_HARNESS = r"""
const fs = require("fs");
const vm = require("vm");
const assert = require("assert");

class ClassList {
  constructor(el) { this.el = el; this._set = new Set(); }
  _syncFrom(value) {
    this._set = new Set(String(value || "").split(/\s+/).filter(Boolean));
  }
  _syncTo() { this.el._className = [...this._set].join(" "); }
  add(...names) { names.forEach(n => n && this._set.add(n)); this._syncTo(); }
  remove(...names) { names.forEach(n => this._set.delete(n)); this._syncTo(); }
  contains(name) { return this._set.has(name); }
  toggle(name, force) {
    const next = force !== undefined ? Boolean(force) : !this._set.has(name);
    if (next) this._set.add(name); else this._set.delete(name);
    this._syncTo();
    return next;
  }
}

class FakeElement {
  constructor(tag) {
    this.tagName = String(tag || "div").toUpperCase();
    this.children = [];
    this.parentNode = null;
    this.attributes = {};
    this.listeners = {};
    this._textContent = "";
    this._className = "";
    this.style = {};
    this.value = "";
    this.type = "";
    this.placeholder = "";
    this.disabled = false;
    this.scrollTop = 0;
    this.scrollHeight = 0;
    this.classList = new ClassList(this);
  }
  get className() { return this._className; }
  set className(val) {
    this._className = String(val || "");
    this.classList._syncFrom(this._className);
  }
  get innerHTML() { throw new Error("unsafe innerHTML must never be accessed"); }
  set innerHTML(_v) { throw new Error("unsafe innerHTML must never be written"); }
  get textContent() {
    if (this.children.length === 0) return this._textContent;
    return this._textContent + this.children.map(c => c.textContent || "").join("");
  }
  set textContent(val) {
    this._textContent = String(val ?? "");
    this.children = [];
  }
  appendChild(child) {
    if (!child) return child;
    child.parentNode = this;
    this.children.push(child);
    return child;
  }
  append(...items) {
    items.forEach(item => this.appendChild(typeof item === "string" ? { textContent: item } : item));
  }
  replaceChildren(...items) {
    this.children = [];
    this._textContent = "";
    this.append(...items);
  }
  setAttribute(k, v) { this.attributes[k] = String(v); }
  getAttribute(k) { return this.attributes[k]; }
  addEventListener(type, fn) {
    this.listeners[type] = this.listeners[type] || [];
    this.listeners[type].push(fn);
  }
  dispatch(type, event = {}) {
    (this.listeners[type] || []).forEach(fn => fn({ target: this, ...event }));
  }
  focus() {}
  remove() {
    if (!this.parentNode) return;
    this.parentNode.children = this.parentNode.children.filter(c => c !== this);
    this.parentNode = null;
  }
}

function findAll(root, predicate, out = []) {
  if (!root || !root.children) return out;
  for (const child of root.children) {
    if (child instanceof FakeElement) {
      if (predicate(child)) out.push(child);
      findAll(child, predicate, out);
    }
  }
  return out;
}

const byId = new Map();
function ensureId(id) {
  if (!byId.has(id)) {
    const el = new FakeElement("div");
    el.attributes.id = id;
    byId.set(id, el);
  }
  return byId.get(id);
}

[
  "messages", "chat-area", "message-input", "send-btn",
  "account-status", "account-subtitle", "cart-count",
  "cart-subtitle", "cart-total", "cart-budget", "cart-remaining",
  "cart-items", "welcome-section", "cart-panel", "cart-backdrop",
].forEach(ensureId);

const storage = new Map();
const sentMessages = [];
const sandbox = {
  console,
  document: {
    createElement: tag => new FakeElement(tag),
    createTextNode: text => ({ textContent: String(text) }),
    getElementById: id => ensureId(id),
    querySelector: () => null,
  },
  sessionStorage: {
    getItem: k => (storage.has(k) ? storage.get(k) : null),
    setItem: (k, v) => storage.set(k, String(v)),
    removeItem: k => storage.delete(k),
  },
  fetch: async () => { throw new Error("fetch stubbed"); },
  prompt: () => null,
  Set, Map, Array, Object, String, Number, Boolean, Math, JSON, RegExp, Error,
};
sandbox.window = sandbox;

const payload = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const appCode = fs.readFileSync(payload.appJsPath, "utf8");
vm.runInNewContext(appCode, sandbox, { filename: "frontend/app.js" });

// Intercept sendMessage so clicking a card button records the exact sent prompt.
sandbox.sendMessage = msg => { sentMessages.push(msg); };

const menuEvents = [
  {
    tool: "get_menu",
    result: {
      success: true,
      data: {
        restaurant_id: "R018",
        restaurant_name: "Masala Junction 18",
        menu: [
          { id: "D0432", name: "Mysore Masala Dosa", price: 409, rating: 3.3, prep_minutes: 25, veg_type: "veg", jain_friendly: false, allergens: [] },
          { id: "D0437", name: "Mysore Masala Dosa (Combo)", price: 272, rating: 4.6, prep_minutes: 20, veg_type: "veg", jain_friendly: false, allergens: [] },
          { id: "D0438", name: "Mysore Masala Dosa (Combo)", price: 341, rating: 3.0, prep_minutes: 18, veg_type: "veg", jain_friendly: false, allergens: [] },
          { id: "D0441", name: "Mysore Masala Dosa (Combo)", price: 341, rating: 3.9, prep_minutes: 15, veg_type: "veg", jain_friendly: false, allergens: [] },
          { id: "D2106", name: "Medu Vada", price: 341, rating: 4.9, prep_minutes: 15, veg_type: "veg", jain_friendly: true, allergens: [] },
          { id: "D3001", name: "Filter Coffee (Regular)", price: 110, rating: null, prep_minutes: null, veg_type: "veg", jain_friendly: true, allergens: ["dairy"] },
        ],
      },
    },
  },
];

sandbox.indexMenuFromToolEvents(menuEvents);

// 1. Markdown dish table with duplicate names & different prices -> cards, no raw pipes!
// Also deliberately feeds WRONG LLM price/variant/rating/prep for D0438 to prove backend overrides it.
const markdownWithDuplicates = [
  "Here are the matching Mysore Masala Dosa options:",
  "",
  "| Dish ID | Name (variant) | Price | Rating | Prep time |",
  "|---|---|---|---|---|",
  "| D0432 | Mysore Masala Dosa | ₹409 | 3.3 | 25 min |",
  "| D0437 | Mysore Masala Dosa (Combo) | ₹272 | 4.6 | 20 min |",
  "| D0438 | Mysore Masala Dosa (Regular) | ₹199 | 4.9 | 5 min |",
  "| D0441 | Mysore Masala Dosa (Combo) | ₹341 | 3.9 | 15 min |",
  "",
  "Pick the exact ID you want!",
].join("\n");

const rendered = sandbox.renderSafeMarkdown(markdownWithDuplicates);
assert.ok(!rendered.textContent.includes("|"), "Rendered output must not expose raw Markdown pipes");
assert.ok(!rendered.textContent.includes("---"), "Rendered output must not expose table separator lines");
assert.ok(rendered.textContent.includes("Here are the matching Mysore Masala Dosa options:"));
assert.ok(rendered.textContent.includes("Pick the exact ID you want!"));

const cards = findAll(rendered, el => el.classList.contains("dish-option-card"));
assert.strictEqual(cards.length, 4, "All 4 dish options must render as cards");

// Duplicate warning banner highlights same-name different-price items.
const dupNotice = findAll(rendered, el => el.classList.contains("menu-duplicate-notice"));
assert.strictEqual(dupNotice.length, 1);
assert.ok(dupNotice[0].textContent.includes("different prices"));

const byIdCard = new Map(cards.map(c => [c.getAttribute("data-dish-id"), c]));

// Backend authority check for D0438: must show ₹341, Combo, 3.0, 18 min (NOT ₹199 / Regular / 4.9 / 5 min).
const d0438Card = byIdCard.get("D0438");
assert.strictEqual(d0438Card.getAttribute("data-dish-price"), "341");
assert.strictEqual(d0438Card.getAttribute("data-verified"), "true");
assert.ok(d0438Card.textContent.includes("ID: D0438"));
assert.ok(d0438Card.textContent.includes("₹341"));
assert.ok(d0438Card.textContent.includes("Combo"));
assert.ok(d0438Card.textContent.includes("★ 3.0"));
assert.ok(d0438Card.textContent.includes("18 min"));
assert.ok(!d0438Card.textContent.includes("₹199"));
assert.ok(!d0438Card.textContent.includes("Regular"));
assert.ok(d0438Card.classList.contains("duplicate-variant"));
assert.ok(d0438Card.textContent.includes("Same name · diff price"));
assert.ok(findAll(d0438Card, el => el.classList.contains("variant-combo")).length === 1);

// D0432 has no variant suffix -> must NOT invent "Regular".
const d0432Card = byIdCard.get("D0432");
assert.strictEqual(findAll(d0432Card, el => el.classList.contains("variant-pill")).length, 0);
assert.ok(!d0432Card.classList.contains("duplicate-variant"));

// D0437 keeps its own ₹272 price distinct from D0438's ₹341.
const d0437Card = byIdCard.get("D0437");
assert.strictEqual(d0437Card.getAttribute("data-dish-price"), "272");
assert.ok(d0437Card.textContent.includes("₹272"));

// 2. Clicking Select D0438 sends EXACT dish ID D0438 (never D0437).
const btn438 = findAll(d0438Card, el => el.classList.contains("dish-select-btn"))[0];
assert.ok(btn438);
assert.strictEqual(btn438.getAttribute("data-select-dish-id"), "D0438");
btn438.dispatch("click");
assert.deepStrictEqual(sentMessages, ["Add D0438 to my cart"]);

// Cart sync uses backend-authoritative price after add_to_cart.
sandbox.processToolEvents([
  {
    tool: "add_to_cart",
    result: {
      success: true,
      data: {
        dish_id: "D0438",
        dish_name: "Mysore Masala Dosa (Combo)",
        restaurant_name: "Masala Junction 18",
        unit_price: 341,
        quantity: 1,
        subtotal: 341,
        cart_total: 341,
        budget: 1000,
      },
    },
  },
]);
assert.strictEqual(ensureId("cart-total").textContent, "₹341");
assert.strictEqual(ensureId("cart-remaining").textContent, "₹659");

// 3. Missing optional rating & prep_minutes fields are cleanly omitted (no NaN/null/invented values).
const missingFieldsTable = [
  "| Dish ID | Name (variant) | Price | Rating | Prep time |",
  "|---|---|---|---|---|",
  "| D3001 | Filter Coffee (Regular) | ₹110 | - | N/A |",
  "| D2106 | Medu Vada | ₹341 | 4.9 | 15 min |",
].join("\n");
const renderedMissing = sandbox.renderSafeMarkdown(missingFieldsTable);
const missingCards = findAll(renderedMissing, el => el.classList.contains("dish-option-card"));
assert.strictEqual(missingCards.length, 2);
const coffeeCard = missingCards.find(c => c.getAttribute("data-dish-id") === "D3001");
assert.strictEqual(findAll(coffeeCard, el => el.classList.contains("rating-pill")).length, 0);
assert.strictEqual(findAll(coffeeCard, el => el.classList.contains("prep-pill")).length, 0);
assert.ok(!coffeeCard.textContent.includes("NaN"));
assert.ok(!coffeeCard.textContent.includes("null"));
assert.ok(coffeeCard.textContent.includes("Regular"));
assert.ok(coffeeCard.textContent.includes("₹110"));

const vadaCard = missingCards.find(c => c.getAttribute("data-dish-id") === "D2106");
assert.ok(vadaCard.textContent.includes("Medu Vada"));
assert.ok(vadaCard.textContent.includes("ID: D2106"));
assert.ok(vadaCard.textContent.includes("₹341"));
assert.ok(vadaCard.textContent.includes("★ 4.9"));
assert.ok(vadaCard.textContent.includes("15 min"));

// 4. Unverified / hallucinated dish ID cannot be clicked to add.
const unverifiedTable = [
  "| Dish ID | Name | Price | Rating | Prep |",
  "|---|---|---|---|---|",
  "| D9999 | Imaginary Dosa | ₹99 | - | - |",
].join("\n");
const renderedUnverified = sandbox.renderSafeMarkdown(unverifiedTable);
const unvCard = findAll(renderedUnverified, el => el.classList.contains("dish-option-card"))[0];
assert.strictEqual(unvCard.getAttribute("data-verified"), "false");
assert.strictEqual(findAll(unvCard, el => el.classList.contains("dish-select-btn")).length, 0);
assert.ok(unvCard.textContent.includes("Unverified"));

// 5. Generic non-dish Markdown table renders as a safe <table> with zero raw pipes.
const genericTable = [
  "| City | Open Restaurants |",
  "|---|---|",
  "| Chennai | 12 |",
  "| Bengaluru | 18 |",
].join("\n");
const renderedGeneric = sandbox.renderSafeMarkdown(genericTable);
assert.ok(!renderedGeneric.textContent.includes("|"));
assert.strictEqual(findAll(renderedGeneric, el => el.tagName === "TABLE").length, 1);
assert.strictEqual(findAll(renderedGeneric, el => el.tagName === "TD").length, 4);

// 6. XSS safety: untrusted HTML stays inert text (no <img> or <script> tags created).
const xssTable = [
  "| Dish ID | Name | Price |",
  "|---|---|---|",
  "| D8888 | <img src=x onerror=alert(1)> | ₹200 |",
].join("\n");
const renderedXss = sandbox.renderSafeMarkdown(xssTable);
assert.strictEqual(findAll(renderedXss, el => el.tagName === "IMG" || el.tagName === "SCRIPT").length, 0);
assert.ok(renderedXss.textContent.includes("<img src=x onerror=alert(1)>"));

// 7. newChat clears indexed backend menu records so stale dishes don't leak.
sandbox.newChat();
const postReset = sandbox.renderSafeMarkdown(
  "| Dish ID | Name | Price |\n|---|---|---|\n| D0438 | Mysore Masala Dosa (Combo) | ₹341 |"
);
const postResetCard = findAll(postReset, el => el.classList.contains("dish-option-card"))[0];
assert.strictEqual(postResetCard.getAttribute("data-verified"), "false");

console.log("FRONTEND_DISH_COMPARISON_TESTS_OK");
"""


class TestFrontendDishComparisonCards(unittest.TestCase):
    def test_markdown_dish_tables_render_verified_responsive_cards(self):
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump({"appJsPath": str(APP_JS_PATH)}, tf)
            payload_path = Path(tf.name)

        try:
            proc = subprocess.run(
                ["node", "-e", _NODE_HARNESS, str(payload_path)],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(
                proc.returncode,
                0,
                f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}",
            )
            self.assertIn("FRONTEND_DISH_COMPARISON_TESTS_OK", proc.stdout)
        finally:
            payload_path.unlink(missing_ok=True)

    def test_mobile_friendly_styles_present_for_dish_options_and_tables(self):
        css = STYLE_CSS_PATH.read_text(encoding="utf-8")
        self.assertIn(".dish-options-grid", css)
        self.assertIn(".dish-option-card", css)
        self.assertIn(".variant-pill", css)
        self.assertIn(".md-table-wrap", css)
        self.assertIn("overflow-x: auto;", css)
        # Ensure mobile media query collapses dish options to 1 column.
        mobile_block = css.split("@media (max-width: 820px)", 1)[1]
        self.assertIn(".dish-options-grid", mobile_block)
        self.assertIn("grid-template-columns: 1fr;", mobile_block)
        self.assertIn(".dish-select-btn", mobile_block)


if __name__ == "__main__":
    unittest.main()
