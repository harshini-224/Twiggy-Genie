import json
import subprocess
import unittest
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parent.parent
APP_JS_PATH = REPO_ROOT / "frontend" / "app.js"
DISHES_JSON_PATH = REPO_ROOT / "datasets" / "dishes.json"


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
  fetch: async () => { throw new Error("fetch not expected in unit test"); },
  prompt: () => null,
  Set, Map, Array, Object, String, Number, Boolean, Math, JSON, RegExp, Error,
};
sandbox.window = sandbox;

const payload = JSON.parse(fs.readFileSync(process.argv[1], "utf8"));
const appCode = fs.readFileSync(payload.appJsPath, "utf8");
vm.runInNewContext(appCode, sandbox, { filename: "frontend/app.js" });

const messages = ensureId("messages");
const menuData = {
  restaurant_id: "R018",
  restaurant_name: "Masala Junction 18",
  count: payload.r018Eligible.length,
  menu: payload.r018Eligible,
};

// 1. All 22 dishes render (no 6-dish slice cap).
const renderedFirst = sandbox.renderDishCards(menuData);
assert.strictEqual(renderedFirst, true, "First render should return true");
const wrapper = messages.children[0];
const allCards = findAll(wrapper, el => el.classList.contains("rec-card"));
assert.strictEqual(allCards.length, 22, "All 22 eligible dishes must be rendered");

// 2. All 4 Mysore Masala Dosa records are present, adjacent, and show exact ID & price.
const cardIds = allCards.map(c => c.getAttribute("data-dish-id"));
const mysoreIds = ["D0432", "D0437", "D0438", "D0441"];
const mysoreIndices = mysoreIds.map(id => cardIds.indexOf(id));
assert.ok(mysoreIndices.every(i => i >= 0), "Every Mysore Masala Dosa record must be rendered");
assert.strictEqual(
  Math.max(...mysoreIndices) - Math.min(...mysoreIndices),
  3,
  "Mysore Masala Dosa entries should be grouped adjacently"
);

const byDishId = new Map(allCards.map(c => [c.getAttribute("data-dish-id"), c]));
assert.strictEqual(byDishId.get("D0432").getAttribute("data-dish-price"), "409");
assert.strictEqual(byDishId.get("D0437").getAttribute("data-dish-price"), "272");
assert.strictEqual(byDishId.get("D0438").getAttribute("data-dish-price"), "341");
assert.strictEqual(byDishId.get("D0441").getAttribute("data-dish-price"), "341");
assert.ok(byDishId.get("D0437").textContent.includes("ID: D0437"));
assert.ok(byDishId.get("D0437").textContent.includes("₹272"));
assert.ok(byDishId.get("D0438").textContent.includes("ID: D0438"));
assert.ok(byDishId.get("D0438").textContent.includes("₹341"));
assert.ok(byDishId.get("D0437").classList.contains("duplicate-variant"));
assert.ok(byDishId.get("D0438").classList.contains("duplicate-variant"));
assert.ok(!byDishId.get("D0432").classList.contains("duplicate-variant"));

// Duplicate notice banner exists.
const notices = findAll(wrapper, el => el.classList.contains("menu-duplicate-notice"));
assert.strictEqual(notices.length, 1);

// 3. Filter input narrows by dish ID, price, and name, updating status count.
const filterInput = findAll(wrapper, el => el.classList.contains("menu-filter-input"))[0];
const countStatus = findAll(wrapper, el => el.classList.contains("menu-count-status"))[0];
assert.ok(filterInput, "Filter input must exist for 20+ dish menu");
assert.strictEqual(countStatus.textContent, "Showing 22 of 22");

filterInput.value = "D0438";
filterInput.dispatch("input");
let visible = findAll(wrapper, el => el.classList.contains("rec-card"));
assert.strictEqual(visible.length, 1);
assert.strictEqual(visible[0].getAttribute("data-dish-id"), "D0438");
assert.strictEqual(countStatus.textContent, "Showing 1 of 22");

filterInput.value = "₹341";
filterInput.dispatch("input");
visible = findAll(wrapper, el => el.classList.contains("rec-card"));
assert.ok(visible.length > 0 && visible.every(c => c.getAttribute("data-dish-price") === "341"));

filterInput.value = "no-such-dish-xyz";
filterInput.dispatch("input");
visible = findAll(wrapper, el => el.classList.contains("rec-card"));
assert.strictEqual(visible.length, 0);
assert.strictEqual(findAll(wrapper, el => el.classList.contains("menu-empty-filter")).length, 1);
assert.strictEqual(countStatus.textContent, "Showing 0 of 22");

filterInput.value = "";
filterInput.dispatch("input");

// 4. Same-name variants toggle filters strictly to duplicate-named dishes.
const toolbarBtns = findAll(wrapper, el => el.classList.contains("menu-toolbar-btn"));
const dupBtn = toolbarBtns.find(b => b.textContent.includes("Same-name variants"));
const expandBtn = toolbarBtns.find(b => b.textContent.includes("Expand all"));
const scrollBox = findAll(wrapper, el => el.classList.contains("menu-scroll-container"))[0];
assert.ok(dupBtn && expandBtn && scrollBox);

dupBtn.dispatch("click");
visible = findAll(wrapper, el => el.classList.contains("rec-card"));
assert.ok(visible.length > 0 && visible.length < 22);
assert.ok(visible.every(c => c.classList.contains("duplicate-variant")));
assert.strictEqual(dupBtn.getAttribute("aria-pressed"), "true");

dupBtn.dispatch("click");
visible = findAll(wrapper, el => el.classList.contains("rec-card"));
assert.strictEqual(visible.length, 22);

// 5. Expand/collapse toggle works for large menus.
assert.strictEqual(scrollBox.classList.contains("expanded"), false);
expandBtn.dispatch("click");
assert.strictEqual(scrollBox.classList.contains("expanded"), true);
assert.strictEqual(expandBtn.getAttribute("aria-expanded"), "true");
assert.strictEqual(expandBtn.textContent, "Compact view");
expandBtn.dispatch("click");
assert.strictEqual(scrollBox.classList.contains("expanded"), false);

// 6. Menu deduplication skips identical menu and re-renders when a price changes.
const renderedDup = sandbox.renderDishCards(menuData);
assert.strictEqual(renderedDup, false, "Identical menu must be deduplicated");
assert.strictEqual(messages.children.length, 1);

const updatedMenu = {
  ...menuData,
  menu: menuData.menu.map(d => (d.id === "D0438" ? { ...d, price: 355 } : d)),
};
const renderedPriceChange = sandbox.renderDishCards(updatedMenu);
assert.strictEqual(renderedPriceChange, true, "Changed price must refresh rendered menu");
assert.strictEqual(messages.children.length, 1, "Refresh updates existing wrapper in place");
const updatedD0438 = findAll(messages.children[0], el => el.getAttribute("data-dish-id") === "D0438")[0];
assert.strictEqual(updatedD0438.getAttribute("data-dish-price"), "355");
assert.ok(updatedD0438.textContent.includes("₹355"));

// 7. Existing cart action card & cart summary display authoritative backend values.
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
        quantity: 2,
        subtotal: 682,
        cart_total: 682,
        budget: 1000,
      },
    },
  },
]);
assert.strictEqual(ensureId("cart-total").textContent, "₹682");
assert.strictEqual(ensureId("cart-budget").textContent, "₹1000");
assert.strictEqual(ensureId("cart-remaining").textContent, "₹318");
const cartActionCards = findAll(messages, el => el.textContent.includes("Mysore Masala Dosa (Combo) (D0438)"));
assert.ok(cartActionCards.length >= 1, "Verified backend cart card must display dish ID & name");
assert.ok(messages.textContent.includes("2 × ₹341 = ₹682"));

// 8. newChat resets deduplication state; small unique menu omits toolbar.
sandbox.newChat();
const smallMenu = {
  restaurant_id: "R999",
  restaurant_name: "Tiny Cafe",
  count: 2,
  menu: [
    { id: "D9001", name: "Idli", price: 90, veg_type: "veg", jain_friendly: true, allergens: [], prep_minutes: 10, rating: 4.5, spice_level: 1 },
    { id: "D9002", name: "Coffee", price: 60, veg_type: "veg", jain_friendly: true, allergens: ["dairy"], prep_minutes: 5, rating: 4.8, spice_level: 0 },
  ],
};
assert.strictEqual(sandbox.renderDishCards(smallMenu), true);
const smallWrapper = messages.children[0];
assert.strictEqual(findAll(smallWrapper, el => el.classList.contains("rec-card")).length, 2);
assert.strictEqual(findAll(smallWrapper, el => el.classList.contains("menu-toolbar")).length, 0);
assert.strictEqual(findAll(smallWrapper, el => el.classList.contains("menu-scroll-container"))[0].classList.contains("expanded"), true);

console.log("FRONTEND_MENU_TESTS_OK");
"""


class TestFrontendMenuRendering(unittest.TestCase):
    def test_full_menu_rendering_duplicates_filtering_and_cart_sync(self):
        dishes = json.loads(DISHES_JSON_PATH.read_text(encoding="utf-8"))
        # Mirror veg user's eligible dishes at R018 (22 of 25 dishes).
        r018_eligible = [
            d for d in dishes
            if d["restaurant_id"] == "R018" and d["veg_type"] == "veg"
        ]
        self.assertEqual(len(r018_eligible), 22)

        import tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".json", encoding="utf-8", delete=False) as tf:
            json.dump({"appJsPath": str(APP_JS_PATH), "r018Eligible": r018_eligible}, tf)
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
            self.assertIn("FRONTEND_MENU_TESTS_OK", proc.stdout)
        finally:
            payload_path.unlink(missing_ok=True)


if __name__ == "__main__":
    unittest.main()
