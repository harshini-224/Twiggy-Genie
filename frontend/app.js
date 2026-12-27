const API_BASE = String(globalThis.TWIGGY_CONFIG?.API_BASE_URL || "").replace(/\/+$/, "");

let accessToken = sessionStorage.getItem("twiggy_token") || "";
let conversationHistory = [];
let isSending = false;

// Deduplication state for recommendation sections (reset on New Chat)
let renderedMenuSignature = null;
let renderedMenuElement = null;
let renderedRestaurantsSignature = null;
let renderedRestaurantsElement = null;

// Authoritative index of backend-returned menu items keyed by uppercase dish ID.
let latestMenuDishesById = new Map();
let latestMenuRestaurantName = "";

const messagesElement = document.getElementById("messages");
const chatAreaElement = document.getElementById("chat-area");
const inputElement = document.getElementById("message-input");
const sendButton = document.getElementById("send-btn");

function updateSessionBadge() {
    const statusEl = document.getElementById("account-status");
    const subEl = document.getElementById("account-subtitle");
    if (!statusEl || !subEl) return;
    if (accessToken) {
        statusEl.textContent = "Session connected";
        subEl.textContent = "Token stored for this tab";
    } else {
        statusEl.textContent = "No token yet";
        subEl.textContent = "Click below to connect";
    }
}

function scrollToBottom() {
    chatAreaElement.scrollTop = chatAreaElement.scrollHeight;
}

// ==================================================
// SAFE MARKDOWN RENDERER (pure DOM, no raw innerHTML)
// Supports **bold**, *italic*, `code`, bullet & numbered lists,
// paragraphs, and safe Markdown tables (dish comparisons -> cards)
// ==================================================

const TABLE_SEPARATOR_RE = /^\s*\|?\s*:?-{3,}:?\s*(\|\s*:?-{3,}:?\s*)+\|?\s*$/;
const DISH_ID_RE = /\b(D\d{3,6})\b/i;

function stripInlineMarkdown(text) {
    return String(text || "")
        .replace(/\*\*([^*]+)\*\*/g, "$1")
        .replace(/`([^`]+)`/g, "$1")
        .replace(/\*([^*\n]+)\*/g, "$1")
        .trim();
}

function splitMarkdownTableRow(line) {
    let trimmed = String(line || "").trim();
    if (trimmed.startsWith("|")) trimmed = trimmed.slice(1);
    if (trimmed.endsWith("|")) trimmed = trimmed.slice(0, -1);
    return trimmed.split("|").map(cell => cell.trim());
}

function isMarkdownTableStart(lines, index) {
    if (index + 1 >= lines.length) return false;
    const header = String(lines[index] || "").trim();
    const separator = String(lines[index + 1] || "").trim();
    if (!header.includes("|")) return false;
    if (!TABLE_SEPARATOR_RE.test(separator)) return false;
    const headerCols = splitMarkdownTableRow(header);
    const sepCols = splitMarkdownTableRow(separator);
    return headerCols.length >= 2 && headerCols.length === sepCols.length;
}

function cleanOptionalTableValue(raw) {
    const cleaned = stripInlineMarkdown(raw);
    if (!cleaned) return null;
    if (/^(?:-|—|–|n\/?a|none|null|unknown)$/i.test(cleaned)) return null;
    return cleaned;
}

function classifyDishTableColumn(headerText) {
    const h = stripInlineMarkdown(headerText).toLowerCase();
    if (/\b(?:dish\s*id|item\s*id|id|code)\b/.test(h)) return "dish_id";
    if (/\bvariant\b/.test(h) && !/\b(?:name|dish|item)\b/.test(h)) return "variant";
    if (/\b(?:name|dish|item)\b/.test(h)) return "name";
    if (/\b(?:price|cost|mrp|rate|amount)\b/.test(h)) return "price";
    if (/\b(?:rating|stars?)\b/.test(h)) return "rating";
    if (/\b(?:prep|preparation|time|minutes?|mins?|eta)\b/.test(h)) return "prep_minutes";
    return "other";
}

function parseDishNameAndVariant(rawName, explicitVariant = null) {
    const cleanedName = stripInlineMarkdown(rawName || "");
    const parenMatch = /^(.*?)\s*\(([^)]+)\)\s*$/.exec(cleanedName);
    const baseName = parenMatch ? parenMatch[1].trim() : cleanedName;
    const suffixVariant = parenMatch ? parenMatch[2].trim() : null;
    const cleanedExplicit = cleanOptionalTableValue(explicitVariant);
    return {
        baseName: baseName || cleanedName,
        variant: cleanedExplicit || suffixVariant || null,
    };
}

function parsePriceValue(raw) {
    const cleaned = cleanOptionalTableValue(raw);
    if (!cleaned) return null;
    const match = /(\d+(?:\.\d+)?)/.exec(cleaned.replace(/,/g, ""));
    if (!match) return null;
    const num = Number(match[1]);
    return Number.isFinite(num) ? num : null;
}

function parseRatingValue(raw) {
    const cleaned = cleanOptionalTableValue(raw);
    if (!cleaned) return null;
    const match = /(\d+(?:\.\d+)?)/.exec(cleaned);
    if (!match) return null;
    const num = Number(match[1]);
    return Number.isFinite(num) && num >= 0 && num <= 5 ? num : null;
}

function parsePrepMinutesValue(raw) {
    const cleaned = cleanOptionalTableValue(raw);
    if (!cleaned) return null;
    const match = /(\d+)/.exec(cleaned);
    if (!match) return null;
    const num = Number(match[1]);
    return Number.isFinite(num) && num > 0 ? num : null;
}

function selectMatchingMenuEventData(events, assistantText = "") {
    const menuDataList = (Array.isArray(events) ? events : [])
        .filter(ev => ev?.tool === "get_menu" && ev?.result?.success === true && ev?.result?.data)
        .map(ev => ev.result.data);
    if (menuDataList.length === 0) return null;
    if (menuDataList.length === 1) return menuDataList[0];

    const textLower = String(assistantText || "").toLowerCase();
    if (textLower) {
        for (let i = menuDataList.length - 1; i >= 0; i--) {
            const candidate = menuDataList[i];
            const rName = String(candidate.restaurant_name || "").trim().toLowerCase();
            const rId = String(candidate.restaurant_id || "").trim().toLowerCase();
            const idMatch = rId && new RegExp(`\\b${rId.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")}\\b`, "i").test(textLower);
            if ((rName && textLower.includes(rName)) || idMatch) {
                return candidate;
            }
        }
    }
    return menuDataList[menuDataList.length - 1];
}

function indexMenuFromToolEvents(events, assistantText = "") {
    if (!Array.isArray(events)) return;
    const selected = selectMatchingMenuEventData(events, assistantText);
    if (!selected) return;
    const menu = Array.isArray(selected.menu) ? selected.menu : [];
    if (menu.length === 0) return;
    const restName = selected.restaurant_name || "";
    const nextMap = new Map();
    menu.forEach(dish => {
        if (!dish || !dish.id) return;
        nextMap.set(String(dish.id).toUpperCase(), {
            ...dish,
            restaurant_id: selected.restaurant_id || "",
            restaurant_name: restName,
        });
    });
    latestMenuDishesById = nextMap;
    latestMenuRestaurantName = restName;
}

function parseDishComparisonTable(headers, rows) {
    const roles = headers.map(classifyDishTableColumn);
    const hasDishIdCol = roles.includes("dish_id");
    const hasNameCol = roles.includes("name");
    const hasPriceCol = roles.includes("price");

    if (!hasDishIdCol && !(hasNameCol && hasPriceCol)) {
        return null;
    }

    const parsedOptions = [];
    rows.forEach(cells => {
        const row = {};
        roles.forEach((role, idx) => {
            if (idx < cells.length && role !== "other" && row[role] === undefined) {
                row[role] = cells[idx];
            }
        });

        let dishId = null;
        if (row.dish_id) {
            const cleanedId = cleanOptionalTableValue(row.dish_id);
            const idMatch = cleanedId ? DISH_ID_RE.exec(cleanedId) : null;
            dishId = idMatch ? idMatch[1].toUpperCase() : cleanedId;
        } else if (row.name) {
            const inlineId = DISH_ID_RE.exec(stripInlineMarkdown(row.name));
            if (inlineId) dishId = inlineId[1].toUpperCase();
        }

        const rawName = cleanOptionalTableValue(row.name);
        if (!dishId && !rawName) return;

        parsedOptions.push({
            dishId: dishId ? String(dishId).toUpperCase() : null,
            rawName: rawName || "",
            explicitVariant: cleanOptionalTableValue(row.variant),
            price: parsePriceValue(row.price),
            rating: parseRatingValue(row.rating),
            prepMinutes: parsePrepMinutesValue(row.prep_minutes),
        });
    });

    if (parsedOptions.length === 0) return null;

    // Require dish IDs or at least one parsed price so generic text tables aren't misread.
    const looksLikeDishes = parsedOptions.some(
        opt => (opt.dishId && DISH_ID_RE.test(opt.dishId)) || opt.price !== null
    );
    return looksLikeDishes ? parsedOptions : null;
}

function resolveDishOptionWithBackend(parsed) {
    const lookupKey = parsed.dishId ? String(parsed.dishId).toUpperCase() : null;
    const backendDish = lookupKey && latestMenuDishesById.has(lookupKey)
        ? latestMenuDishesById.get(lookupKey)
        : null;

    if (backendDish) {
        const { baseName, variant } = parseDishNameAndVariant(backendDish.name);
        return {
            dishId: String(backendDish.id),
            fullName: String(backendDish.name),
            baseName,
            variant,
            price: backendDish.price !== undefined && backendDish.price !== null
                ? Number(backendDish.price)
                : null,
            rating: backendDish.rating !== undefined && backendDish.rating !== null
                ? Number(backendDish.rating)
                : null,
            prepMinutes: backendDish.prep_minutes !== undefined && backendDish.prep_minutes !== null
                ? Number(backendDish.prep_minutes)
                : null,
            vegType: backendDish.veg_type || null,
            jainFriendly: Boolean(backendDish.jain_friendly),
            allergens: Array.isArray(backendDish.allergens) ? backendDish.allergens : null,
            restaurantName: backendDish.restaurant_name || latestMenuRestaurantName || null,
            verified: true,
        };
    }

    const { baseName, variant } = parseDishNameAndVariant(parsed.rawName, parsed.explicitVariant);
    return {
        dishId: parsed.dishId || null,
        fullName: parsed.rawName || baseName || "Dish option",
        baseName: baseName || parsed.rawName || "Dish option",
        variant,
        price: parsed.price,
        rating: parsed.rating,
        prepMinutes: parsed.prepMinutes,
        vegType: null,
        jainFriendly: false,
        allergens: null,
        restaurantName: null,
        verified: false,
    };
}

function getVariantBadgeClass(variant) {
    const v = String(variant || "").trim().toLowerCase();
    if (v === "combo") return "variant-combo";
    if (v === "large") return "variant-large";
    if (v === "special") return "variant-special";
    if (v === "regular") return "variant-regular";
    if (v === "coastal") return "variant-coastal";
    return "variant-other";
}

function createDishIdPill(dishId) {
    const idPill = document.createElement("span");
    idPill.className = "dish-id-pill";
    idPill.textContent = `ID: ${dishId}`;
    return idPill;
}

function renderDishComparisonCards(parsedOptions) {
    const resolved = parsedOptions.map(resolveDishOptionWithBackend);

    const nameCounts = new Map();
    const pricesByName = new Map();
    resolved.forEach(opt => {
        const key = normalizeDishNameKey(opt.fullName);
        if (!key) return;
        nameCounts.set(key, (nameCounts.get(key) || 0) + 1);
        if (!pricesByName.has(key)) pricesByName.set(key, new Set());
        if (opt.price !== null) pricesByName.get(key).add(opt.price);
    });

    const hasSameNameDiffPrice = [...pricesByName.values()].some(set => set.size > 1);
    const hasDuplicates = [...nameCounts.values()].some(c => c > 1);

    const container = document.createElement("div");
    container.className = "dish-comparison-block";

    const header = document.createElement("div");
    header.className = "dish-comparison-header";
    header.textContent = `Dish options (${resolved.length})`;
    container.appendChild(header);

    if (hasSameNameDiffPrice) {
        const warn = document.createElement("div");
        warn.className = "menu-duplicate-notice";
        warn.textContent = "⚠ Same-name items have different prices. Select by exact Dish ID.";
        container.appendChild(warn);
    } else if (hasDuplicates) {
        const warn = document.createElement("div");
        warn.className = "menu-duplicate-notice";
        warn.textContent = "ℹ Multiple entries share the same name. Confirm by exact Dish ID.";
        container.appendChild(warn);
    }

    const grid = document.createElement("div");
    grid.className = "dish-options-grid";

    resolved.forEach(opt => {
        const nameKey = normalizeDishNameKey(opt.fullName);
        const dupCount = nameCounts.get(nameKey) || 0;
        const diffPrices = (pricesByName.get(nameKey)?.size || 0) > 1;
        const isDuplicate = dupCount > 1;

        const card = document.createElement("div");
        card.className = isDuplicate
            ? "dish-option-card duplicate-variant"
            : "dish-option-card";
        if (opt.dishId) card.setAttribute("data-dish-id", opt.dishId);
        if (opt.price !== null) card.setAttribute("data-dish-price", String(opt.price));
        card.setAttribute("data-verified", String(opt.verified));

        const top = document.createElement("div");
        top.className = "dish-option-top";

        const titleWrap = document.createElement("div");
        titleWrap.className = "dish-option-title-wrap";

        const nameEl = document.createElement("div");
        nameEl.className = "dish-option-name";
        nameEl.textContent = opt.baseName;
        titleWrap.appendChild(nameEl);

        if (opt.variant) {
            const variantPill = document.createElement("span");
            variantPill.className = `variant-pill ${getVariantBadgeClass(opt.variant)}`;
            variantPill.textContent = opt.variant;
            titleWrap.appendChild(variantPill);
        }

        top.appendChild(titleWrap);

        if (opt.price !== null) {
            const priceEl = document.createElement("div");
            priceEl.className = "rec-price dish-option-price";
            priceEl.textContent = `₹${opt.price}`;
            top.appendChild(priceEl);
        }

        card.appendChild(top);

        const metaRow = document.createElement("div");
        metaRow.className = "dish-option-meta";

        if (opt.dishId) {
            metaRow.appendChild(createDishIdPill(opt.dishId));
        }

        if (opt.rating !== null) {
            const rating = document.createElement("span");
            rating.className = "rating-pill";
            rating.textContent = `★ ${opt.rating.toFixed(1)}`;
            metaRow.appendChild(rating);
        }

        if (opt.prepMinutes !== null) {
            const prep = document.createElement("span");
            prep.className = "prep-pill";
            prep.textContent = `${opt.prepMinutes} min`;
            metaRow.appendChild(prep);
        }

        if (metaRow.children.length > 0) {
            card.appendChild(metaRow);
        }

        const badgeRow = document.createElement("div");
        badgeRow.className = "badges-row";
        if (opt.verified) {
            const vegInfo = formatVegBadge(opt.vegType, opt.jainFriendly);
            if (vegInfo) {
                const vBadge = document.createElement("span");
                vBadge.className = `diet-badge ${vegInfo.cls}`;
                vBadge.textContent = vegInfo.label;
                badgeRow.appendChild(vBadge);
            }
        }
        if (diffPrices) {
            const dupBadge = document.createElement("span");
            dupBadge.className = "diet-badge duplicate-badge";
            dupBadge.textContent = "Same name · diff price";
            badgeRow.appendChild(dupBadge);
        } else if (isDuplicate) {
            const dupBadge = document.createElement("span");
            dupBadge.className = "diet-badge duplicate-badge";
            dupBadge.textContent = `${dupCount} entries · check ID`;
            badgeRow.appendChild(dupBadge);
        }
        if (badgeRow.children.length > 0) {
            card.appendChild(badgeRow);
        }

        if (opt.dishId && opt.verified) {
            const selectBtn = document.createElement("button");
            selectBtn.type = "button";
            selectBtn.className = "dish-select-btn";
            selectBtn.setAttribute("data-select-dish-id", opt.dishId);
            selectBtn.setAttribute(
                "aria-label",
                `Select ${opt.fullName} (${opt.dishId})${opt.price !== null ? ` for ₹${opt.price}` : ""}`
            );
            selectBtn.textContent = `Select ${opt.dishId}`;
            const lockedDishId = opt.dishId;
            selectBtn.addEventListener("click", () => {
                sendMessage(`Add ${lockedDishId} to my cart`);
            });
            card.appendChild(selectBtn);
        } else if (opt.dishId && !opt.verified) {
            const unverifiedNote = document.createElement("div");
            unverifiedNote.className = "dish-unverified-note";
            unverifiedNote.textContent = "Unverified — load menu to confirm exact ID & price";
            card.appendChild(unverifiedNote);
        }

        grid.appendChild(card);
    });

    container.appendChild(grid);
    return container;
}

function renderSafeGenericTable(headers, rows) {
    const wrap = document.createElement("div");
    wrap.className = "md-table-wrap";

    const table = document.createElement("table");
    table.className = "md-table";

    const thead = document.createElement("thead");
    const headTr = document.createElement("tr");
    headers.forEach(cell => {
        const th = document.createElement("th");
        appendInlineMarkdown(th, cell);
        headTr.appendChild(th);
    });
    thead.appendChild(headTr);
    table.appendChild(thead);

    const tbody = document.createElement("tbody");
    rows.forEach(rowCells => {
        const tr = document.createElement("tr");
        headers.forEach((_, idx) => {
            const td = document.createElement("td");
            appendInlineMarkdown(td, rowCells[idx] ?? "");
            tr.appendChild(td);
        });
        tbody.appendChild(tr);
    });
    table.appendChild(tbody);

    wrap.appendChild(table);
    return wrap;
}

function appendInlineMarkdown(parent, text) {
    const tokenRegex = /(\*\*[^*]+\*\*|`[^`]+`|\*[^*\n]+\*)/g;
    let lastIndex = 0;
    let match;

    while ((match = tokenRegex.exec(text)) !== null) {
        if (match.index > lastIndex) {
            parent.appendChild(
                document.createTextNode(text.slice(lastIndex, match.index))
            );
        }

        const token = match[0];
        if (token.startsWith("**") && token.endsWith("**")) {
            const strong = document.createElement("strong");
            strong.textContent = token.slice(2, -2);
            parent.appendChild(strong);
        } else if (token.startsWith("`") && token.endsWith("`")) {
            const code = document.createElement("code");
            code.textContent = token.slice(1, -1);
            parent.appendChild(code);
        } else if (token.startsWith("*") && token.endsWith("*")) {
            const em = document.createElement("em");
            em.textContent = token.slice(1, -1);
            parent.appendChild(em);
        } else {
            parent.appendChild(document.createTextNode(token));
        }

        lastIndex = tokenRegex.lastIndex;
    }

    if (lastIndex < text.length) {
        parent.appendChild(document.createTextNode(text.slice(lastIndex)));
    }
}

function renderSafeMarkdown(text) {
    const container = document.createElement("div");
    container.className = "md-content";

    const lines = String(text || "").replace(/\r\n/g, "\n").split("\n");
    let currentList = null;
    let currentListType = null;
    let paragraphLines = [];

    function flushParagraph() {
        if (paragraphLines.length === 0) return;
        const p = document.createElement("p");
        paragraphLines.forEach((line, idx) => {
            if (idx > 0) p.appendChild(document.createElement("br"));
            appendInlineMarkdown(p, line);
        });
        container.appendChild(p);
        paragraphLines = [];
    }

    function flushList() {
        if (!currentList) return;
        container.appendChild(currentList);
        currentList = null;
        currentListType = null;
    }

    for (let i = 0; i < lines.length; i++) {
        const rawLine = lines[i];
        const line = rawLine.trim();

        if (!line) {
            flushParagraph();
            flushList();
            continue;
        }

        if (isMarkdownTableStart(lines, i)) {
            flushParagraph();
            flushList();
            const headers = splitMarkdownTableRow(lines[i]);
            const bodyRows = [];
            i += 2; // Skip header and separator lines.
            while (i < lines.length) {
                const bodyLine = String(lines[i] || "").trim();
                if (!bodyLine || !bodyLine.includes("|")) {
                    i -= 1;
                    break;
                }
                if (TABLE_SEPARATOR_RE.test(bodyLine)) {
                    i += 1;
                    continue;
                }
                bodyRows.push(splitMarkdownTableRow(bodyLine));
                i += 1;
            }
            if (bodyRows.length > 0) {
                const dishOptions = parseDishComparisonTable(headers, bodyRows);
                if (dishOptions) {
                    container.appendChild(renderDishComparisonCards(dishOptions));
                } else {
                    container.appendChild(renderSafeGenericTable(headers, bodyRows));
                }
            }
            continue;
        }

        const bulletMatch = /^[-*•]\s+(.+)$/.exec(line);
        const numberedMatch = /^\d+\.\s+(.+)$/.exec(line);

        if (bulletMatch) {
            flushParagraph();
            if (currentListType !== "ul") {
                flushList();
                currentList = document.createElement("ul");
                currentListType = "ul";
            }
            const li = document.createElement("li");
            appendInlineMarkdown(li, bulletMatch[1]);
            currentList.appendChild(li);
        } else if (numberedMatch) {
            flushParagraph();
            if (currentListType !== "ol") {
                flushList();
                currentList = document.createElement("ol");
                currentListType = "ol";
            }
            const li = document.createElement("li");
            appendInlineMarkdown(li, numberedMatch[1]);
            currentList.appendChild(li);
        } else {
            flushList();
            paragraphLines.push(rawLine.trimEnd());
        }
    }

    flushParagraph();
    flushList();
    return container;
}

// ==================================================
// CHAT MESSAGE BUILDERS
// ==================================================

function formatProviderLabel(provider) {
    const p = String(provider || "").toLowerCase();
    if (p === "ollama") return "🏠 Genie running locally (Ollama)";
    if (p === "groq") return "⚡ Genie powered by Groq";
    return "";
}

function addMessage(content, role, options = {}) {
    const row = document.createElement("div");
    row.className = `message-row ${role === "user" ? "user" : "bot"}`;

    const avatar = document.createElement("div");
    avatar.className = `msg-avatar ${role === "user" ? "user" : "bot"}`;
    avatar.textContent = role === "user" ? "Y" : "✨";

    const bubble = document.createElement("div");
    if (role === "user") {
        bubble.className = "message user-message";
        bubble.textContent = content;
    } else if (options.isError) {
        bubble.className = "message bot-message error-message";
        bubble.appendChild(renderSafeMarkdown(content));
    } else {
        bubble.className = "message bot-message";
        bubble.appendChild(renderSafeMarkdown(content));
        const providerLabel = formatProviderLabel(options.provider);
        if (providerLabel) {
            const badge = document.createElement("div");
            badge.className = `provider-badge ${String(options.provider).toLowerCase()}`;
            badge.textContent = providerLabel;
            bubble.appendChild(badge);
        }
    }

    row.append(avatar, bubble);
    messagesElement.appendChild(row);
    scrollToBottom();
    return row;
}

function addTypingIndicator() {
    const row = document.createElement("div");
    row.className = "message-row bot";

    const avatar = document.createElement("div");
    avatar.className = "msg-avatar bot";
    avatar.textContent = "✨";

    const bubble = document.createElement("div");
    bubble.className = "message bot-message typing-bubble";

    const dots = document.createElement("div");
    dots.className = "typing-dots";
    dots.append(
        document.createElement("span"),
        document.createElement("span"),
        document.createElement("span")
    );

    const label = document.createElement("span");
    label.textContent = "Genie is checking menus...";

    bubble.append(dots, label);
    row.append(avatar, bubble);
    messagesElement.appendChild(row);
    scrollToBottom();
    return row;
}

// ==================================================
// TOKEN MANAGEMENT
// ==================================================

function getAccessToken() {
    if (accessToken) return accessToken;

    const token = prompt("Enter your Twiggy Genie access token:");
    if (!token || !token.trim()) return null;

    accessToken = token.trim();
    sessionStorage.setItem("twiggy_token", accessToken);
    updateSessionBadge();
    return accessToken;
}

function changeAccessToken() {
    const token = prompt("Paste a fresh Twiggy Genie access token:", accessToken || "");
    if (token === null) return;
    accessToken = token.trim();
    if (accessToken) {
        sessionStorage.setItem("twiggy_token", accessToken);
    } else {
        sessionStorage.removeItem("twiggy_token");
    }
    updateSessionBadge();
}

async function continueAsDemoUser() {
    const button = document.getElementById("demo-login-btn");
    const status = document.getElementById("demo-login-status");
    if (!button || button.disabled) return;

    button.disabled = true;
    button.textContent = "Connecting...";
    if (status) status.textContent = "Creating a secure demo session...";

    try {
        const response = await fetch(`${API_BASE}/api/auth/demo`, { method: "POST" });
        const data = await response.json().catch(() => null);
        if (!response.ok) {
            const detail = typeof data?.detail === "string" ? data.detail : `Demo login failed (HTTP ${response.status}).`;
            throw new Error(detail);
        }
        if (typeof data?.access_token !== "string" || !data.access_token.trim()) {
            throw new Error("The server did not return a demo access token.");
        }

        sessionStorage.setItem("twiggy_token", data.access_token);
        accessToken = data.access_token;
        newChat();
        updateSessionBadge();
        updateCart({ items: [], item_count: 0, total: 0, budget: 500, remaining_budget: 500 });
        document.getElementById("welcome-section").style.display = "none";
        addMessage("You're connected as a demo user. Ask Genie to find food, check your cart, or explore the menu.", "assistant");
        if (status) status.textContent = "Demo session ready.";
        inputElement.focus();
    } catch (error) {
        const message = error instanceof Error ? error.message : "Could not start a demo session. Please try again.";
        if (status) status.textContent = message;
        addMessage(`Demo login failed: ${message}`, "assistant", { isError: true });
    } finally {
        button.disabled = false;
        button.textContent = "Continue as Demo User";
    }
}

// ==================================================
// STRUCTURED ERROR PARSING (never shows [object Object])
// ==================================================

function redactForConsole(value) {
    if (typeof value === "string") {
        return value
            .replace(/gsk_[A-Za-z0-9_-]{8,}/g, "[REDACTED_KEY]")
            .replace(/(Bearer\s+)[A-Za-z0-9._-]+/gi, "$1[REDACTED]");
    }
    if (Array.isArray(value)) return value.map(redactForConsole);
    if (value && typeof value === "object") {
        const clean = {};
        Object.keys(value).forEach(k => {
            if (/token|authorization|api_?key|secret/i.test(k)) {
                clean[k] = "[REDACTED]";
            } else {
                clean[k] = redactForConsole(value[k]);
            }
        });
        return clean;
    }
    return value;
}

function extractErrorMessage(detail) {
    if (typeof detail === "string" && detail.trim()) {
        return detail.trim();
    }
    if (Array.isArray(detail) && detail.length > 0) {
        return detail
            .map(item => (typeof item === "object" && item?.msg ? item.msg : String(item)))
            .join("; ");
    }
    if (detail && typeof detail === "object") {
        if (typeof detail.message === "string" && detail.message.trim()) {
            return detail.message.trim();
        }
        if (typeof detail.error === "string" && detail.error.trim()) {
            return detail.error.trim();
        }
        if (typeof detail.provider_message === "string" && detail.provider_message.trim()) {
            return detail.provider_message.trim();
        }
    }
    return "";
}

function formatHttpError(status, payload, responseHeaders) {
    const detail = payload && typeof payload === "object" ? payload.detail : payload;
    const detailObj = detail && typeof detail === "object" && !Array.isArray(detail) ? detail : null;
    const rawMsg = extractErrorMessage(detail);

    if (status === 400) {
        return rawMsg || "That request couldn't be processed. Please double-check the details and try again.";
    }

    if (status === 401) {
        accessToken = "";
        sessionStorage.removeItem("twiggy_token");
        updateSessionBadge();
        return "Your session token is invalid or expired. Please enter a fresh token to continue. 🔑";
    }

    if (status === 429) {
        const isDaily = Boolean(detailObj?.is_daily_quota_exhausted);
        const headerWait = responseHeaders?.get?.("Retry-After");
        const retrySecs = detailObj?.retry_after_seconds ?? (headerWait ? Number(headerWait) : null);

        if (isDaily) {
            return "⏳ Genie's daily AI quota has been reached for now. Please try again after the quota resets — your cart and saved preferences are safe.";
        }
        if (retrySecs && Number.isFinite(retrySecs) && retrySecs > 0) {
            const waitLabel = retrySecs >= 60
                ? `${Math.ceil(retrySecs / 60)} min`
                : `${Math.ceil(retrySecs)} sec`;
            return `⏳ Genie is temporarily busy right now (rate limit reached). Please wait about **${waitLabel}** and try again.`;
        }
        return "⏳ Genie is temporarily busy right now (rate limit reached). Please wait a moment and try again.";
    }

    if (status === 502 || status === 503) {
        return rawMsg
            ? `The AI service is temporarily unavailable: ${rawMsg}`
            : "The AI service is temporarily unavailable. Please try again shortly.";
    }

    if (status >= 500) {
        return "Something went wrong on the server while talking to Genie. Please try again in a moment.";
    }

    return rawMsg || `Request failed (HTTP ${status}). Please try again.`;
}

// ==================================================
// TOOL ACTIVITY & REAL BACKEND RECOMMENDATION CARDS
// ==================================================

const TOOL_LABELS = {
    search_restaurants: "Searched restaurants",
    get_menu: "Checked menu",
    add_to_cart: "Updated cart",
    view_cart: "Loaded cart",
    preview_order: "Prepared preview",
    place_order: "Placed order",
    track_order: "Tracked order",
    cancel_order: "Cancelled order",
};

function buildMenuSignature(data) {
    const restId = String(data?.restaurant_id || "");
    const dishKeys = (Array.isArray(data?.menu) ? data.menu : [])
        .map(d => `${String(d?.id || d?.name || "")}@${d?.price ?? ""}`)
        .sort();
    return `${restId}:${dishKeys.join(",")}`;
}

function buildRestaurantsSignature(data) {
    const city = String(data?.searched_city || "").toLowerCase();
    const cuisine = String(data?.requested_cuisine || "").toLowerCase();
    const restIds = (Array.isArray(data?.restaurants) ? data.restaurants : [])
        .map(r => String(r?.id || r?.name || ""))
        .sort();
    return `${city}:${cuisine}:${restIds.join(",")}`;
}

function renderToolActivity(events, options = {}) {
    if (!Array.isArray(events) || events.length === 0) return;

    const skipSameMenu = Boolean(options.skipSameMenu);
    const skipSameSearch = Boolean(options.skipSameSearch);
    const seen = new Set();
    const bar = document.createElement("div");
    bar.className = "tool-activity-bar";

    events.forEach(event => {
        const data = event?.result?.data;
        const ok = event?.result && event.result.success === true;

        // Suppress redundant cached or already-displayed search/menu activity chips.
        if (ok && (event.tool === "get_menu" || event.tool === "search_restaurants")) {
            if (data?.cached === true) return;
            if (event.tool === "get_menu" && skipSameMenu) return;
            if (event.tool === "search_restaurants" && skipSameSearch) return;
        }

        const dedupKey = `${event.tool}:${ok ? "ok" : "warn"}`;
        if (seen.has(dedupKey)) return;
        seen.add(dedupKey);

        const chip = document.createElement("span");
        chip.className = `tool-chip ${ok ? "ok" : "warn"}`;
        let label = TOOL_LABELS[event.tool] || event.tool;
        if (ok && (event.tool === "place_order" || event.tool === "track_order")) {
            const orderId = Number(data?.order_id);
            const status = String(data?.status || "").toUpperCase();
            if (Number.isInteger(orderId) && orderId > 0) {
                label = `${event.tool === "place_order" ? "Placed" : "Tracked"} Order #${orderId}`;
                if (status) label += ` · ${status}`;
            }
        }
        chip.textContent = `${ok ? "✓" : "⚠"} ${label}`;
        bar.appendChild(chip);
    });

    if (bar.children.length > 0) {
        messagesElement.appendChild(bar);
    }
}

function formatVegBadge(vegType, jainFriendly) {
    const v = String(vegType || "").toLowerCase();
    if (jainFriendly) return { label: "Jain", cls: "jain" };
    if (v === "veg") return { label: "Veg", cls: "veg" };
    if (v === "egg") return { label: "Egg", cls: "egg" };
    if (v === "nonveg") return { label: "Non-Veg", cls: "nonveg" };
    return null;
}

function renderRestaurantCards(data) {
    const restaurants = Array.isArray(data?.restaurants) ? data.restaurants : [];
    if (restaurants.length === 0) return false;

    const signature = buildRestaurantsSignature(data);
    if (signature === renderedRestaurantsSignature) {
        return false; // Already rendered identically — skip duplicate.
    }

    const isUpdate = Boolean(renderedRestaurantsElement && renderedRestaurantsElement.parentNode);
    const wrapper = isUpdate ? renderedRestaurantsElement : document.createElement("div");
    wrapper.replaceChildren();
    wrapper.className = "cards-wrapper";

    const heading = document.createElement("div");
    heading.className = "cards-heading";
    const cityLabel = data.searched_city ? ` in ${data.searched_city}` : "";
    heading.textContent = `🍴 Open restaurants${cityLabel} (${restaurants.length})`;
    wrapper.appendChild(heading);

    const grid = document.createElement("div");
    grid.className = "cards-grid";

    restaurants.slice(0, 6).forEach(rest => {
        const card = document.createElement("div");
        card.className = "rec-card";

        const top = document.createElement("div");
        top.className = "rec-card-top";

        const title = document.createElement("div");
        title.className = "rec-title";
        title.textContent = rest.name || "Restaurant";

        top.appendChild(title);
        if (rest.rating !== undefined && rest.rating !== null) {
            const rating = document.createElement("span");
            rating.className = "rating-pill";
            rating.textContent = `★ ${Number(rest.rating).toFixed(1)}`;
            top.appendChild(rating);
        }

        const meta = document.createElement("div");
        meta.className = "rec-meta";
        const parts = [];
        if (rest.cuisine) parts.push(rest.cuisine);
        if (rest.city) parts.push(rest.city);
        if (rest.price_band) parts.push("₹".repeat(Math.min(4, Number(rest.price_band))));
        if (rest.eligible_dish_count !== undefined) {
            parts.push(`${rest.eligible_dish_count} eligible dishes`);
        }
        meta.textContent = parts.join(" · ");

        card.append(top, meta);
        grid.appendChild(card);
    });

    wrapper.appendChild(grid);
    if (!isUpdate) {
        messagesElement.appendChild(wrapper);
    }
    renderedRestaurantsSignature = signature;
    renderedRestaurantsElement = wrapper;
    return true;
}

function normalizeDishNameKey(name) {
    return String(name || "").trim().toLowerCase();
}

function countDishesByName(dishes) {
    const counts = new Map();
    (Array.isArray(dishes) ? dishes : []).forEach(dish => {
        const key = normalizeDishNameKey(dish?.name);
        if (!key) return;
        counts.set(key, (counts.get(key) || 0) + 1);
    });
    return counts;
}

function sortDishesForDisplay(dishes) {
    return [...(Array.isArray(dishes) ? dishes : [])].sort((a, b) => {
        const nameCmp = normalizeDishNameKey(a?.name).localeCompare(
            normalizeDishNameKey(b?.name)
        );
        if (nameCmp !== 0) return nameCmp;
        const priceA = Number(a?.price ?? Number.MAX_SAFE_INTEGER);
        const priceB = Number(b?.price ?? Number.MAX_SAFE_INTEGER);
        if (priceA !== priceB) return priceA - priceB;
        return String(a?.id || "").localeCompare(String(b?.id || ""));
    });
}

function filterDishesForDisplay(dishes, query, duplicatesOnly, nameCounts) {
    const q = String(query || "").trim().toLowerCase();
    return (Array.isArray(dishes) ? dishes : []).filter(dish => {
        const key = normalizeDishNameKey(dish?.name);
        if (duplicatesOnly && (nameCounts.get(key) || 0) <= 1) {
            return false;
        }
        if (!q) return true;
        const name = String(dish?.name || "").toLowerCase();
        const id = String(dish?.id || "").toLowerCase();
        const price = dish?.price !== undefined && dish?.price !== null
            ? String(dish.price)
            : "";
        return (
            name.includes(q)
            || id.includes(q)
            || price.includes(q.replace(/^₹\s*/, ""))
        );
    });
}

function buildDishCard(dish, restaurantName, nameCounts) {
    const nameKey = normalizeDishNameKey(dish?.name);
    const duplicateCount = nameCounts.get(nameKey) || 0;
    const isDuplicateName = duplicateCount > 1;

    const card = document.createElement("div");
    card.className = isDuplicateName ? "rec-card duplicate-variant" : "rec-card";
    if (dish?.id) {
        card.setAttribute("data-dish-id", String(dish.id));
    }
    if (dish?.price !== undefined && dish?.price !== null) {
        card.setAttribute("data-dish-price", String(dish.price));
    }

    const top = document.createElement("div");
    top.className = "rec-card-top";

    const title = document.createElement("div");
    title.className = "rec-title";
    title.textContent = dish.name || "Dish";

    top.appendChild(title);
    if (dish.rating !== undefined && dish.rating !== null) {
        const rating = document.createElement("span");
        rating.className = "rating-pill";
        rating.textContent = `★ ${Number(dish.rating).toFixed(1)}`;
        top.appendChild(rating);
    }

    const idPriceRow = document.createElement("div");
    idPriceRow.className = "dish-id-price-row";

    const price = document.createElement("div");
    price.className = "rec-price";
    price.textContent = dish.price !== undefined && dish.price !== null
        ? `₹${dish.price}`
        : "";
    idPriceRow.appendChild(price);

    if (dish.id) {
        idPriceRow.appendChild(createDishIdPill(dish.id));
    }

    const meta = document.createElement("div");
    meta.className = "rec-meta";
    const metaParts = [];
    const cardRestaurantName = restaurantName || dish.restaurant_name || "";
    if (cardRestaurantName) metaParts.push(cardRestaurantName);
    if (dish.prep_minutes) metaParts.push(`${dish.prep_minutes} min prep`);
    if (dish.spice_level > 0) metaParts.push(`Spice ${dish.spice_level}/5`);
    meta.textContent = metaParts.join(" · ");

    const badges = document.createElement("div");
    badges.className = "badges-row";
    const vegInfo = formatVegBadge(dish.veg_type, dish.jain_friendly);
    if (vegInfo) {
        const badge = document.createElement("span");
        badge.className = `diet-badge ${vegInfo.cls}`;
        badge.textContent = vegInfo.label;
        badges.appendChild(badge);
    }
    if (isDuplicateName) {
        const dupBadge = document.createElement("span");
        dupBadge.className = "diet-badge duplicate-badge";
        dupBadge.textContent = `${duplicateCount} entries · check ID & price`;
        badges.appendChild(dupBadge);
    }

    card.append(top, idPriceRow, meta, badges);

    if (Array.isArray(dish.allergens)) {
        const note = document.createElement("div");
        note.className = "allergen-note";
        note.textContent = dish.allergens.length > 0
            ? `Listed allergens: ${dish.allergens.join(", ")}`
            : "Listed allergens: None";
        card.appendChild(note);
    }

    return card;
}

function dishMatchesConstraints(dish, maxPrice, spicyRequested, minSpiceLevel) {
    if (maxPrice !== null && maxPrice !== undefined && Number.isFinite(Number(maxPrice))) {
        const priceNum = Number(dish?.price);
        if (!Number.isFinite(priceNum) || priceNum > Number(maxPrice)) {
            return false;
        }
    }
    if (spicyRequested) {
        const spiceNum = Number(dish?.spice_level);
        if (!Number.isFinite(spiceNum) || spiceNum < Number(minSpiceLevel || 3)) {
            return false;
        }
    }
    return true;
}

function renderDishCards(data) {
    const rawDishes = Array.isArray(data?.menu) ? data.menu : [];
    const maxPrice = data?.requested_max_price ?? null;
    const spicyRequested = Boolean(data?.requested_spicy);
    const minSpiceLevel = Number(data?.spicy_min_level || 3);
    const hasConstraints = (maxPrice !== null && maxPrice !== undefined) || spicyRequested;

    if (rawDishes.length === 0 && !hasConstraints) return false;

    const signature = `${buildMenuSignature(data)}::mp=${maxPrice ?? ""}::sp=${spicyRequested ? minSpiceLevel : ""}`;
    if (signature === renderedMenuSignature) {
        return false; // Same restaurant, dish IDs, prices & filters already displayed — skip duplicate.
    }

    const allDishes = sortDishesForDisplay(rawDishes);
    const constrainedDishes = hasConstraints
        ? allDishes.filter(d => dishMatchesConstraints(d, maxPrice, spicyRequested, minSpiceLevel))
        : allDishes;

    let activeDishes = hasConstraints ? constrainedDishes : allDishes;
    let showingAllEligible = !hasConstraints;

    const isUpdate = Boolean(renderedMenuElement && renderedMenuElement.parentNode);
    const wrapper = isUpdate ? renderedMenuElement : document.createElement("div");
    wrapper.replaceChildren();
    wrapper.className = "cards-wrapper menu-cards-wrapper";

    const headerRow = document.createElement("div");
    headerRow.className = "menu-header-row";

    const heading = document.createElement("div");
    heading.className = "cards-heading";
    const restName = data.restaurant_name ? ` from ${data.restaurant_name}` : "";
    const criteriaParts = [];
    if (spicyRequested) criteriaParts.push(`spicy (${minSpiceLevel}/5+)`);
    if (maxPrice !== null && maxPrice !== undefined) criteriaParts.push(`under ₹${maxPrice}`);
    const criteriaLabel = criteriaParts.length > 0 ? `${criteriaParts.join(" ")} ` : "";
    heading.textContent = hasConstraints
        ? `🍽️ Matching ${criteriaLabel}dishes${restName} (${constrainedDishes.length})`
        : `🍽️ Eligible dishes${restName} (${allDishes.length})`;
    headerRow.appendChild(heading);

    const countStatus = document.createElement("span");
    countStatus.className = "menu-count-status";
    countStatus.textContent = `Showing ${activeDishes.length} of ${allDishes.length}`;
    headerRow.appendChild(countStatus);

    wrapper.appendChild(headerRow);

    let nameCounts = countDishesByName(activeDishes);
    let duplicateEntryCount = activeDishes.filter(
        d => (nameCounts.get(normalizeDishNameKey(d?.name)) || 0) > 1
    ).length;
    let duplicateGroupCount = [...nameCounts.values()].filter(c => c > 1).length;

    const dupNotice = document.createElement("div");
    dupNotice.className = "menu-duplicate-notice";
    function syncDuplicateNotice() {
        if (duplicateGroupCount > 0) {
            dupNotice.textContent = `ℹ ${duplicateGroupCount} dish ${duplicateGroupCount === 1 ? "name has" : "names have"} multiple separate menu entries (${duplicateEntryCount} items). Confirm by exact Dish ID and price.`;
            dupNotice.style.display = "";
        } else {
            dupNotice.textContent = "";
            dupNotice.style.display = "none";
        }
    }
    syncDuplicateNotice();
    wrapper.appendChild(dupNotice);

    let searchQuery = "";
    let duplicatesOnly = false;
    let isExpanded = activeDishes.length <= 6;

    const scrollBox = document.createElement("div");
    scrollBox.className = isExpanded ? "menu-scroll-container expanded" : "menu-scroll-container";

    const grid = document.createElement("div");
    grid.className = "cards-grid";
    scrollBox.appendChild(grid);

    function paintVisibleDishes() {
        const visible = filterDishesForDisplay(
            activeDishes,
            searchQuery,
            duplicatesOnly,
            nameCounts
        );
        grid.replaceChildren();
        countStatus.textContent = hasConstraints && !showingAllEligible
            ? `Showing ${visible.length} matching of ${allDishes.length} eligible`
            : `Showing ${visible.length} of ${allDishes.length}`;

        if (visible.length === 0) {
            const empty = document.createElement("div");
            empty.className = "menu-empty-filter";
            empty.textContent = hasConstraints && !showingAllEligible && !searchQuery
                ? `No dishes from ${data.restaurant_name || "this restaurant"} match ${criteriaLabel.trim()}.`
                : "No dishes match your filter. Try another name, dish ID, or price.";
            grid.appendChild(empty);
            return;
        }

        visible.forEach(dish => {
            grid.appendChild(buildDishCard(dish, data.restaurant_name, nameCounts));
        });
    }

    if (allDishes.length > 6 || duplicateGroupCount > 0 || (hasConstraints && allDishes.length > constrainedDishes.length)) {
        const toolbar = document.createElement("div");
        toolbar.className = "menu-toolbar";

        if (allDishes.length > 6) {
            const searchInput = document.createElement("input");
            searchInput.type = "search";
            searchInput.className = "menu-filter-input";
            searchInput.placeholder = "Filter by dish name, ID (e.g. D0438), or price...";
            searchInput.setAttribute("aria-label", "Filter menu dishes");
            searchInput.addEventListener("input", event => {
                searchQuery = event.target.value;
                paintVisibleDishes();
            });
            toolbar.appendChild(searchInput);
        }

        if (hasConstraints && allDishes.length > constrainedDishes.length) {
            const constraintBtn = document.createElement("button");
            constraintBtn.type = "button";
            constraintBtn.className = "menu-toolbar-btn";
            constraintBtn.setAttribute("aria-pressed", "false");
            constraintBtn.textContent = `Show all eligible (${allDishes.length})`;
            constraintBtn.addEventListener("click", () => {
                showingAllEligible = !showingAllEligible;
                activeDishes = showingAllEligible ? allDishes : constrainedDishes;
                nameCounts = countDishesByName(activeDishes);
                duplicateEntryCount = activeDishes.filter(
                    d => (nameCounts.get(normalizeDishNameKey(d?.name)) || 0) > 1
                ).length;
                duplicateGroupCount = [...nameCounts.values()].filter(c => c > 1).length;
                syncDuplicateNotice();
                constraintBtn.classList.toggle("active", showingAllEligible);
                constraintBtn.setAttribute("aria-pressed", String(showingAllEligible));
                constraintBtn.textContent = showingAllEligible
                    ? `Show matching only (${constrainedDishes.length})`
                    : `Show all eligible (${allDishes.length})`;
                paintVisibleDishes();
            });
            toolbar.appendChild(constraintBtn);
        }

        if (duplicateGroupCount > 0) {
            const dupBtn = document.createElement("button");
            dupBtn.type = "button";
            dupBtn.className = "menu-toolbar-btn";
            dupBtn.setAttribute("aria-pressed", "false");
            dupBtn.textContent = `Same-name variants (${duplicateEntryCount})`;
            dupBtn.addEventListener("click", () => {
                duplicatesOnly = !duplicatesOnly;
                dupBtn.classList.toggle("active", duplicatesOnly);
                dupBtn.setAttribute("aria-pressed", String(duplicatesOnly));
                paintVisibleDishes();
            });
            toolbar.appendChild(dupBtn);
        }

        if (allDishes.length > 6) {
            const expandBtn = document.createElement("button");
            expandBtn.type = "button";
            expandBtn.className = "menu-toolbar-btn";
            expandBtn.setAttribute("aria-expanded", "false");
            expandBtn.textContent = `Expand all (${allDishes.length})`;
            expandBtn.addEventListener("click", () => {
                isExpanded = !isExpanded;
                scrollBox.classList.toggle("expanded", isExpanded);
                expandBtn.setAttribute("aria-expanded", String(isExpanded));
                expandBtn.textContent = isExpanded
                    ? "Compact view"
                    : `Expand all (${allDishes.length})`;
            });
            toolbar.appendChild(expandBtn);
        }

        wrapper.appendChild(toolbar);
    }

    paintVisibleDishes();
    wrapper.appendChild(scrollBox);
    if (!isUpdate) {
        messagesElement.appendChild(wrapper);
    }
    renderedMenuSignature = signature;
    renderedMenuElement = wrapper;
    return true;
}

// ==================================================
// CART MANAGEMENT
// ==================================================

function updateCart(data) {
    if (!data) return;

    const items = data.items || [];
    const total = Number(data.total || 0);
    const budget = Number(data.budget || 0);
    const remaining = Number(data.remaining_budget ?? (budget - total));

    document.getElementById("cart-count").textContent =
        data.item_count ?? items.reduce((sum, item) => sum + Number(item.quantity || 0), 0);

    document.getElementById("cart-subtitle").textContent =
        `${items.length} ${items.length === 1 ? "item" : "items"}`;

    document.getElementById("cart-total").textContent = `₹${total}`;
    document.getElementById("cart-budget").textContent = `₹${budget}`;
    document.getElementById("cart-remaining").textContent = `₹${remaining}`;

    const cartItems = document.getElementById("cart-items");
    cartItems.replaceChildren();

    if (items.length === 0) {
        const empty = document.createElement("div");
        empty.className = "empty-cart";

        const icon = document.createElement("span");
        icon.textContent = "🛒";

        const title = document.createElement("h4");
        title.textContent = "Your cart is empty";

        const description = document.createElement("p");
        description.textContent = "Ask Genie to find something delicious and add it to your cart.";

        empty.append(icon, title, description);
        cartItems.appendChild(empty);
        return;
    }

    items.forEach(item => {
        const card = document.createElement("div");
        card.className = "cart-item-card";

        const name = document.createElement("strong");
        name.textContent = item.dish_id
            ? `${item.dish_name} (${item.dish_id})`
            : item.dish_name;

        const row = document.createElement("div");
        row.className = "cart-item-row";

        const qty = document.createElement("span");
        qty.textContent = `${item.quantity} × ₹${item.unit_price}`;

        const subtotal = document.createElement("span");
        subtotal.className = "cart-item-subtotal";
        subtotal.textContent = `₹${item.subtotal}`;

        row.append(qty, subtotal);
        card.append(name, row);
        cartItems.appendChild(card);
    });
}

function renderCartActionCard(data) {
    if (!data || !data.dish_id) return;

    const wrapper = document.createElement("div");
    wrapper.className = "cards-wrapper";

    const heading = document.createElement("div");
    heading.className = "cards-heading";
    heading.textContent = "🛒 Added to cart (verified backend price)";
    wrapper.appendChild(heading);

    const card = document.createElement("div");
    card.className = "rec-card";

    const top = document.createElement("div");
    top.className = "rec-card-top";

    const title = document.createElement("div");
    title.className = "rec-title";
    title.textContent = `${data.dish_name || "Dish"} (${data.dish_id})`;
    top.appendChild(title);

    const price = document.createElement("div");
    price.className = "rec-price";
    if (data.unit_price !== undefined && data.unit_price !== null) {
        const qty = Number(data.quantity || 1);
        const subtotal = data.subtotal !== undefined && data.subtotal !== null
            ? data.subtotal
            : Number(data.unit_price) * qty;
        price.textContent = `${qty} × ₹${data.unit_price} = ₹${subtotal}`;
    }

    const meta = document.createElement("div");
    meta.className = "rec-meta";
    const parts = [];
    if (data.restaurant_name) parts.push(data.restaurant_name);
    if (data.cart_total !== undefined && data.cart_total !== null) {
        parts.push(`Cart total: ₹${data.cart_total}`);
    }
    if (data.budget !== undefined && data.budget !== null) {
        const remaining = Number(data.budget) - Number(data.cart_total || 0);
        parts.push(`Remaining budget: ₹${remaining}`);
    }
    meta.textContent = parts.join(" · ");

    card.append(top, price, meta);
    wrapper.appendChild(card);
    messagesElement.appendChild(wrapper);
}

function updateCartSummaryFromBackend(data) {
    if (!data) return;
    if (data.cart_total !== undefined && data.cart_total !== null) {
        document.getElementById("cart-total").textContent = `₹${Number(data.cart_total)}`;
    }
    if (data.budget !== undefined && data.budget !== null) {
        const budget = Number(data.budget);
        document.getElementById("cart-budget").textContent = `₹${budget}`;
        if (data.cart_total !== undefined && data.cart_total !== null) {
            document.getElementById("cart-remaining").textContent =
                `₹${budget - Number(data.cart_total)}`;
        }
    }
}

function processToolEvents(events, assistantText = "") {
    if (!Array.isArray(events) || events.length === 0) return;

    let lastSearchData = null;
    const addedItems = [];

    events.forEach(event => {
        if (!event.result?.success) return;
        const data = event.result.data;

        if (event.tool === "view_cart") {
            updateCart(data);
        } else if (event.tool === "add_to_cart") {
            addedItems.push(data);
            updateCartSummaryFromBackend(data);
        } else if (event.tool === "place_order") {
            updateCart({
                items: [],
                item_count: 0,
                total: 0,
                budget: 0,
                remaining_budget: 0,
            });
        } else if (event.tool === "search_restaurants") {
            lastSearchData = data;
        }
    });

    const lastMenuData = selectMatchingMenuEventData(events, assistantText);
    const successfulMenus = events
        .filter(event => event?.tool === "get_menu" && event?.result?.success === true)
        .map(event => event.result.data)
        .filter(data => data && Array.isArray(data.menu));
    const replyLower = String(assistantText || "").toLowerCase();
    const mentionedMenus = successfulMenus.filter(data => {
        const name = String(data.restaurant_name || "").trim().toLowerCase();
        const id = String(data.restaurant_id || "").trim().toLowerCase();
        return (name && replyLower.includes(name)) || (id && replyLower.includes(id));
    });
    const visibleMenus = mentionedMenus.length > 0 ? mentionedMenus : successfulMenus;
    const aggregateMenuData = visibleMenus.length > 1
        ? {
            restaurant_id: visibleMenus.map(data => data.restaurant_id || "").join(","),
            restaurant_name: "",
            city: visibleMenus[0].city || "",
            requested_max_price: visibleMenus[0].requested_max_price,
            requested_spicy: visibleMenus[0].requested_spicy,
            spicy_min_level: visibleMenus[0].spicy_min_level,
            menu: visibleMenus.flatMap(data => data.menu.map(dish => ({
                ...dish,
                restaurant_name: data.restaurant_name || "",
            }))),
        }
        : (visibleMenus[0] || lastMenuData);

    const isSameMenu = Boolean(
        lastMenuData
        && `${buildMenuSignature(lastMenuData)}::mp=${lastMenuData.requested_max_price ?? ""}::sp=${lastMenuData.requested_spicy ? (lastMenuData.spicy_min_level || 3) : ""}` === renderedMenuSignature
    );
    const isSameSearch = Boolean(
        lastSearchData && buildRestaurantsSignature(lastSearchData) === renderedRestaurantsSignature
    );

    renderToolActivity(events, {
        skipSameMenu: isSameMenu,
        skipSameSearch: isSameSearch,
    });

    addedItems.forEach(item => renderCartActionCard(item));

    if (aggregateMenuData) {
        indexMenuFromToolEvents(events, assistantText);
        renderDishCards(aggregateMenuData);
    } else if (lastSearchData) {
        renderRestaurantCards(lastSearchData);
    }

    scrollToBottom();
}

// ==================================================
// SEND MESSAGE
// ==================================================

async function sendMessage(messageOverride = null) {
    if (isSending) return;

    const message = (messageOverride || inputElement.value).trim();
    if (!message) return;

    const token = getAccessToken();
    if (!token) {
        addMessage("Please enter a valid access token to start chatting. 🔑", "assistant", { isError: true });
        return;
    }

    document.getElementById("welcome-section").style.display = "none";
    addMessage(message, "user");

    conversationHistory.push({
        role: "user",
        content: message,
    });

    inputElement.value = "";
    isSending = true;
    sendButton.disabled = true;

    const typingRow = addTypingIndicator();

    try {
        const response = await fetch(`${API_BASE}/api/agent/chat`, {
            method: "POST",
            headers: {
                "Content-Type": "application/json",
                "Authorization": `Bearer ${token}`,
            },
            body: JSON.stringify({
                message: message,
                conversation_history: conversationHistory.slice(0, -1),
            }),
        });

        let data = null;
        try {
            data = await response.json();
        } catch (parseErr) {
            console.error("[Twiggy Genie] Non-JSON error response", {
                status: response.status,
                error: String(parseErr),
            });
        }

        typingRow.remove();

        if (!response.ok) {
            console.error("[Twiggy Genie] API error", redactForConsole({
                status: response.status,
                body: data,
            }));
            const friendlyMessage = formatHttpError(response.status, data, response.headers);
            addMessage(friendlyMessage, "assistant", { isError: true });
            conversationHistory.pop();
            return;
        }

        const assistantText = data?.response || "I got a response, though it was empty. Could you try asking again?";
        const activeProvider = data?.provider || data?.usage?.provider || null;
        if (data?.fallback_used && String(activeProvider || "").toLowerCase() === "ollama") {
            const notice = document.createElement("div");
            notice.className = "tool-activity-bar";
            const chip = document.createElement("span");
            chip.className = "tool-chip ok";
            chip.textContent = "Groq is busy, so Genie switched to its local AI engine. You can continue ordering! 😊";
            notice.appendChild(chip);
            messagesElement.appendChild(notice);
        }
        // Index backend menu items before rendering assistant text so any
        // dish comparison table resolves against authoritative DB records.
        indexMenuFromToolEvents(data?.tool_events, assistantText);

        addMessage(assistantText, "assistant", { provider: activeProvider });

        const statusLabel = document.querySelector(".online-status");
        if (statusLabel && activeProvider) {
            const dot = document.createElement("span");
            dot.className = "status-dot";
            statusLabel.replaceChildren(
                dot,
                document.createTextNode(formatProviderLabel(activeProvider))
            );
        }

        conversationHistory.push({
            role: "assistant",
            content: assistantText,
        });

        processToolEvents(data?.tool_events, assistantText);
    } catch (error) {
        typingRow.remove();
        console.error("[Twiggy Genie] Network/client error", redactForConsole(String(error)));
        addMessage(
            "I couldn't reach the Twiggy Genie server. Make sure the FastAPI backend is running on `http://127.0.0.1:8000` and try again.",
            "assistant",
            { isError: true }
        );
        conversationHistory.pop();
    } finally {
        isSending = false;
        sendButton.disabled = false;
        inputElement.focus();
    }
}

function sendSuggestion(message) {
    sendMessage(message);
}

function handleKeyPress(event) {
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        sendMessage();
    }
}

function toggleCart() {
    document.getElementById("cart-panel").classList.toggle("open");
    document.getElementById("cart-backdrop").classList.toggle("open");
}

function newChat() {
    conversationHistory = [];
    renderedMenuSignature = null;
    renderedMenuElement = null;
    renderedRestaurantsSignature = null;
    renderedRestaurantsElement = null;
    latestMenuDishesById = new Map();
    latestMenuRestaurantName = "";
    messagesElement.replaceChildren();
    document.getElementById("welcome-section").style.display = "block";
    inputElement.focus();
}

// Initial state
updateSessionBadge();
updateCart({
    items: [],
    item_count: 0,
    total: 0,
    budget: 500,
    remaining_budget: 500,
});
