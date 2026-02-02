
# -- coding: utf-8 --
"""
Hybrid Offer generator (RAG + Excel-priced BOM with GPT-4o dimension-based calculations)

Pipeline:
1) Parse ALL items from the user's free-text note (name/category/qty/color/dimensions/materials) via GPT-5.
2) For each item:
   a) Try to retrieve an approximate matching catalog item from embedded PDFs and extract a priced line.
      → Ask user if they want this retrieved item.
   b) If user rejects catalog item OR no catalog hit:
        - Compute price from Excel using:
            - dimensions_cm + Excel rows (unit, density_kg_per_m3, thickness_mm)
            - GPT-5 does the FULL numeric calculation using a strict formula
              based on volume, density, unit price, wastage factor and category minimum.
            - If GPT-5 still fails (invalid/negative price), Python falls back to
              a deterministic geometric calculation using the same Excel sheet.
   c) If both catalog and Excel pricing fail, decline with a message.
3) Build a PDF with Description + Dimensions and "Pricing: $X × Qty N = $Y" per item.

Hard rules:
- NEVER output $0.00: if GPT gives invalid pricing, deterministic fallback pricing is applied.
"""

import os, re, json, uuid, math
from datetime import datetime
from typing import List, Dict, Any, Optional, Tuple

import fitz
import pandas as pd
from dotenv import load_dotenv

from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.retrievers import BM25Retriever
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from openai import AzureOpenAI


DEBUG = True

COST_BOOK_PATH = "cost_book_cleaned.xlsx"
EXCEL_SHEET: Optional[str] = None  # auto-detect first sheet

# ---------- Pricing realism knobs ----------
WASTAGE_FACTOR = 1.25
CATEGORY_MIN_USD = {
    "table": 80.0,
    "desk": 100.0,
    "futon": 140.0,
    "sofa": 160.0,
    "shelf": 40.0,
    "chair": 50.0,
    "bed": 160.0,
    "nightstand": 50.0,
}
GENERIC_MIN_USD = 50.0

# ---------- Decline messages ----------
DECLINE_ITEM_MSG = (
    "Currently we dont have the item but we will notify you within 1 week if we can deliver it"
)
DECLINE_MSG = DECLINE_ITEM_MSG

# ============================================================
# Azure OpenAI / FHGenie GPT-4o client
# ============================================================

load_dotenv()

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT", "").strip()
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY", "").strip()
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-05-01-preview")
AZURE_DEPLOYMENT_NAME_ = "gpt-4o-2024-11-20"  # your FHGenie deployment name

if not AZURE_OPENAI_ENDPOINT or not AZURE_OPENAI_API_KEY:
    print("⚠️  Azure OpenAI environment variables missing. Please set AZURE_OPENAI_ENDPOINT and AZURE_OPENAI_API_KEY.")

client = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
)


def gpt_chat(messages: List[Dict[str, str]], json_mode: bool = False) -> str:
    """
    Wrapper around Azure OpenAI Chat Completions.
    - We DO NOT send temperature or max_tokens (they caused 400 errors before).
    - If json_mode=True, we use response_format={"type": "json_object"}.
    """
    try:
        params: Dict[str, Any] = {
            "model": AZURE_DEPLOYMENT_NAME_,
            "messages": messages,
        }
        if json_mode:
            params["response_format"] = {"type": "json_object"}

        resp = client.chat.completions.create(**params)
        choice = resp.choices[0]
        return choice.message.content or ""
    except Exception as e:
        print(f"❌ GPT-4o error: {e}")
        return ""


# -----------------------------
# Small numeric + JSON helpers
# -----------------------------

def _to_float(x) -> Optional[float]:
    try:
        v = float(x)
        if not (v == v):  # NaN
            return None
        if v in (float("inf"), float("-inf")):
            return None
        return v
    except Exception:
        return None


_TRAILING_COMMAS = re.compile(r",\s*([}\]])")
_SINGLE_QUOTE = re.compile(r"(?<=[:\s\[,])'([^']*)'(?=\s*[,}\]])")


def extract_json_object(text: str) -> Optional[dict]:
    if not text:
        return None
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
    start, end = t.find("{"), t.rfind("}")
    if start == -1 or end == -1 or end <= start:
        return None
    t = _TRAILING_COMMAS.sub(r"\1", t[start: end + 1])
    t = _SINGLE_QUOTE.sub(r'"\1"', t)
    try:
        return json.loads(t)
    except Exception:
        return None


# ============================================================
# Load Offer Documents + Vector Stores
# ============================================================

def load_offer_documents(folder_path: str):
    print(f"📂 Loading from '{folder_path}'...")
    chunked_docs, full_docs = [], []
    splitter = RecursiveCharacterTextSplitter(chunk_size=450, chunk_overlap=150)

    for file in os.listdir(folder_path):
        if not file.lower().endswith(".pdf"):
            continue
        path = os.path.join(folder_path, file)
        raw = PyMuPDFLoader(path).load()

        base = os.path.splitext(file)[0].lower()
        category_hint = base.replace("-", " ").replace("_", " ")
        first_token = category_hint.split()[0] if category_hint else ""

        full = raw[0].copy()
        full.page_content = "\n".join(d.page_content for d in raw)
        full.metadata = (full.metadata or {}) | {
            "source_file": file,
            "category": first_token,
        }
        full_docs.append(full)

        prepared = []
        for d in raw:
            d.metadata = (d.metadata or {}) | {
                "source_file": file,
                "category": first_token,
            }
            d.page_content = f"TITLE: {base}\nCONTENT:\n{d.page_content}"
            prepared.append(d)

        chunked_docs.extend(splitter.split_documents(prepared))

    if not chunked_docs:
        raise RuntimeError(f"No PDFs found in '{folder_path}'.")

    print(f"✅ Loaded {len(chunked_docs)} chunks from {len(full_docs)} PDFs.")
    return chunked_docs, full_docs


# Stronger retrieval model
EMB_MODEL = "BAAI/bge-small-en-v1.5"


def create_vectorstores(docs, faiss_path="faiss_index"):
    embedding = HuggingFaceEmbeddings(
        model_name=EMB_MODEL,
        encode_kwargs={"normalize_embeddings": True},
    )
    vs = FAISS.from_documents(docs, embedding)
    vs.save_local(faiss_path)
    bm25 = BM25Retriever.from_documents(docs)
    return vs, bm25


# ============================================================
# Intent utils / filters / hybrid search
# ============================================================

FURNITURE_TYPES = [
    "bed",
    "sofa",
    "couch",
    "chair",
    "table",
    "desk",
    "wardrobe",
    "cabinet",
    "shelf",
    "bookshelf",
    "dresser",
    "nightstand",
    "stool",
    "bench",
    "futon",
    "recliner",
    "mirror",
    "lamp",
]

COLORS = [
    "black",
    "white",
    "brown",
    "oak",
    "walnut",
    "grey",
    "gray",
    "beige",
    "natural",
    "espresso",
    "red",
    "blue",
    "copper",
    "dark oak",
    "dark walnut",
]

MATERIALS_KNOWN = [
    "wood",
    "wooden",
    "engineered wood",
    "bamboo",
    "rattan",
    "teak",
    "metal",
    "steel",
    "iron",
    "plywood",
    "leather",
    "fabric",
    "plastic",
    "glass",
    "oak",
    "pine",
    "mdf",
    "particleboard",
    "foam",
    "glass fiber",
    "fiberglass",
]

FOLD_SYNS = (
    "foldable",
    "folding",
    "collapsible",
    "portable",
    "fold-away",
    "fold away",
    "fold up",
)

EXCLUDE_KEYWORDS = [
    "connector",
    "connectors",
    "cover",
    "covers",
    "replacement",
    "tool",
    "clip",
    "bolt",
    "leg",
    "kit",
    "spare",
    "part",
    "accessory",
    "accessories",
    "fastener",
    "screw",
    "bracket",
    "joint",
    "hardware",
]


def parse_intent(q: str):
    ql = q.lower()
    ftype = next((t for t in FURNITURE_TYPES if t in ql), None)
    color = next((c for c in COLORS if c in ql), None)
    material = next((m for m in MATERIALS_KNOWN if m in ql), None)
    return {"type": ftype, "color": color, "material": material, "ql": ql}


def expand_query(q: str, intent):
    ql = q.lower()
    parts = [ql]
    if intent["type"] == "table":
        parts += ["table", "tables"] + list(FOLD_SYNS)
    if "light" in ql:
        parts += ["lightweight", "light weight", "light-weight", "portable"]
    return " ".join(parts)


def looks_like_main_furniture(text: str, intent: dict) -> bool:
    low = text.lower()
    t = intent.get("type")
    if t and t not in low:
        return False
    if any(bad in low for bad in EXCLUDE_KEYWORDS):
        return False
    good = {
        "chair",
        "sofa",
        "couch",
        "table",
        "desk",
        "bench",
        "stool",
        "bed",
        "wardrobe",
        "futon",
        "recliner",
        "shelf",
        "nightstand",
        "mirror",
        "lamp",
    }
    return any(w in low for w in good) if t else True


def hybrid_search(query, faiss_store, bm25_retriever, k=18):
    dense = faiss_store.similarity_search_with_score(query, k=k * 2)
    sparse = bm25_retriever.invoke(query)[: k * 2]

    scores, pool = {}, {}
    for i, (d, _) in enumerate(dense):
        pool[id(d)] = d
        scores[id(d)] = scores.get(id(d), 0.0) + 1.0 / (1 + i)
    for i, d in enumerate(sparse):
        pool[id(d)] = d
        scores[id(d)] = scores.get(id(d), 0.0) + 1.0 / (1 + i)

    ranked = sorted(pool.values(), key=lambda doc: scores[id(doc)], reverse=True)
    return ranked[:k]


def metadata_filter(docs, intent):
    if not intent["type"]:
        return docs
    t = intent["type"]
    keep = []
    for d in docs:
        cat = (d.metadata or {}).get("category", "")
        text = d.page_content.lower()
        if t in cat or f" {t} " in (" " + text + " ") or text.startswith(f"title: {t}"):
            keep.append(d)
    return keep or docs


# ============================================================
# Material normalization helper (for BOM & catalog)
# ============================================================

def normalize_materials(raw) -> List[Dict[str, Any]]:
    """
    Normalize materials.
    Always output at least:
        - name: str
        - unit: "kg"
        - quantity: numeric (default 1.0)
    """
    norm: List[Dict[str, Any]] = []
    if not raw:
        return norm

    if isinstance(raw, (str, dict)):
        raw = [raw]

    for m in raw:
        # Case 1: string like "metal / rattan"
        if isinstance(m, str):
            parts = re.split(r"[\/,]| and ", m.lower())
            for p in parts:
                name = p.strip()
                if not name:
                    continue
                norm.append({
                    "name": name,
                    "unit": "kg",        # default unit for pricing
                    "quantity": 1.0      # default quantity
                })

        # Case 2: dict
        elif isinstance(m, dict):
            name = str(m.get("name", "")).strip().lower()
            if not name:
                continue
            unit = str(m.get("unit", "kg")).strip().lower()
            try:
                qty = float(m.get("quantity", 1.0))
            except Exception:
                qty = 1.0

            norm.append({
                "name": name,
                "unit": unit if unit else "kg",
                "quantity": qty if qty > 0 else 1.0,
            })

    return norm


# ============================================================
# Multi-item BOM extraction via GPT-4o (JSON mode) — SAFE
# ============================================================

BOM_ALLOWED_CATEGORIES = [
    "bed", "sofa", "chair", "table", "shelf", "desk", "nightstand",
    "bench", "stool", "wardrobe", "cabinet"
]


def build_multi_bom_prompt(user_text: str, allowed_materials: List[str]) -> str:
    mats = "\n".join(f"- {m}" for m in allowed_materials[:300])
    cats = ", ".join(BOM_ALLOWED_CATEGORIES)

    return f"""
SYSTEM INSTRUCTIONS (STRICT — DO NOT VIOLATE):
You MUST extract items EXACTLY as referred to in the user note.

- ❌ DO NOT rename items.
- ❌ DO NOT change the category meaning.
- ❌ DO NOT invent new products, materials, colors, or dimensions.
- ❌ DO NOT hallucinate.

- ✔ Use the exact noun phrases from the user as 'name' (e.g., "foldable shelf", "dining chair").
- ✔ If a field is missing (color, dimensions, brand, materials), leave it empty or null.
- ✔ Convert mm to cm where possible (830 mm → 83 cm).
- ✔ Category MUST be one of: {cats}

ITEM FORMAT (all keys must exist, but values may be empty strings or null):
{{
  "items": [
    {{
      "name": "<exact text from user>",
      "category": "<one of: {cats}>",
      "qty": <integer>,
      "color": "<as written in user note or empty>",
      "dimensions_cm": {{
          "w": <number or null>,
          "d": <number or null>,
          "h": <number or null>
      }},
      "materials": [
        {{"name": "<material from allowed list or empty>", "unit": "", "quantity": 0.0}}
      ]
    }}
  ]
}}

ALLOWED MATERIALS (case-insensitive):
{mats}

USER NOTE:
{user_text}

OUTPUT STRICTLY JSON ONLY. NO MARKDOWN, NO TEXT OUTSIDE JSON.
"""


def get_bom_from_gpt5(user_text: str, allowed_materials: List[str]) -> List[Dict[str, Any]]:
    prompt = build_multi_bom_prompt(user_text, allowed_materials)

    for attempt in range(3):
        raw = gpt_chat(
            [
                {
                    "role": "system",
                    "content": "Return ONLY a valid JSON object with an 'items' array and nothing else.",
                },
                {"role": "user", "content": prompt},
            ],
            json_mode=True,
        )

        obj = extract_json_object(raw)
        if obj and isinstance(obj.get("items"), list) and obj["items"]:
            items = obj["items"]
            for it in items:
                it["materials"] = normalize_materials(it.get("materials", []))
            print(f"✅ BOM parsed successfully on attempt {attempt+1}: {len(items)} item(s)")
            return items

        print(f"⚠ Multi-BOM parse failed (attempt {attempt+1}). Raw: {raw[:200]}...")

    return []


# ============================================================
# Catalog extraction (GPT-4o + regex fallback + hard keyword)
# ============================================================

JSON_SYSTEM = (
    "You extract product line items from catalog text. "
    "Return STRICT JSON ONLY with an 'items' array. No markdown, no prose."
)

PRICE_RE = re.compile(r"(?P<cur>€|EUR|\$|USD)\s*(?P<num>\d{1,3}(?:[.,]\d{3})*(?:[.,]\d{2})?)")

CATEGORY_SYNS = {
    "bed": ["bed", "frame"],
    "shelf": ["shelf", "rack", "storage shelf", "metal shelf"],
    "chair": ["chair", "dining chair", "seat"],
    "table": ["table", "desk", "work table"],
    "sofa": ["sofa", "couch", "sectional"],
}


def extract_items_via_llm(user_query, context, max_items=1):
    schema_hint = {
        "items": [
            {
                "pos": 1,
                "qty": 1,
                "unit": "pc",
                "name": "Product name",
                "material": "Wood",
                "dimensions": "200x160x40 cm",
                "brand": "Brand",
                "description": "Short line.",
                "price": 999.99,
                "currency": "USD",
            }
        ]
    }

    prompt = (
        "USER REQUEST:\n" + user_query +
        "\n\nCATALOG EXCERPT:\n" + context +
        "\n\nTASK:\n"
        f"- Select up to {max_items} matching product line items.\n"
        "- Extract brand, dimensions, and numeric price if available.\n"
        "- Merge multi-line titles.\n"
        "Return strictly this JSON:\n"
        + json.dumps(schema_hint, ensure_ascii=False)
    )

    raw = gpt_chat(
        [
            {"role": "system", "content": JSON_SYSTEM},
            {"role": "user", "content": prompt},
        ],
        json_mode=True,
    )

    obj = extract_json_object(raw)
    if obj and isinstance(obj.get("items"), list):
        return obj

    if DEBUG:
        print("⚠ Catalog JSON parse failed:", (raw or "")[:300])
    return {"items": []}


def looks_like_title_line(s: str) -> bool:
    s = s.strip()
    if not s or re.match(r"^\s*(€|\$|usd|eur)\b", s.lower()):
        return False
    return 8 <= len(s) <= 200 and len(re.findall(r"[A-Za-z]", s)) >= 6


def _title_score(line: str, intent_type: Optional[str]) -> int:
    s = line.strip()
    if len(s) < 6 or len(s) > 120 or re.search(r"^\s*(€|\$|\d)", s):
        return -5
    score = 1
    if intent_type and intent_type in s.lower():
        score += 4
    score += min(sum(1 for w in re.findall(r"[A-Za-z]+", s) if w[0].isupper()), 4)
    if "," in s or " - " in s:
        score += 1
    return score


def extract_items_rule_based(context: str, intent: dict, max_items=1):
    lines = [l.strip() for l in context.splitlines() if l.strip()]
    items = []

    for i, line in enumerate(lines):
        m = PRICE_RE.search(line)
        if not m:
            continue

        window_idx = range(max(0, i - 8), min(len(lines), i + 9))
        best_k, best_sc = None, -999

        for k in window_idx:
            cand = lines[k]
            sc = _title_score(cand, intent.get("type"))
            if sc > best_sc and looks_like_title_line(cand):
                best_sc, best_k = sc, k

        if best_k is None:
            best_k = i

        title = lines[best_k]
        amount = None
        try:
            amount = float(re.sub(r"[^\d.]", "", m.group("num").replace(",", "")))
        except Exception:
            pass

        cur = "USD" if m.group("cur") in ("$", "USD") else "EUR"

        items.append(
            {
                "pos": len(items) + 1,
                "qty": 1,
                "unit": "pc",
                "name": title or "Item",
                "material": None,
                "dimensions": None,
                "brand": None,
                "description": "",
                "price": amount,
                "currency": cur,
            }
        )

        if len(items) >= max_items:
            break

    return items


def catalog_best_item_for_spec(
    spec: Dict[str, Any],
    faiss_store,
    bm25_retriever,
    all_chunks,
    full_docs,
) -> Optional[Dict[str, Any]]:
    """
    Try FAISS/BM25 → synonym-expanded search → hard keyword scan over all chunks
    → GPT-4o catalog extraction → rule-based regex fallback.

    If a priced catalog item is found, return it (with original price).
    Otherwise, return None so Excel pricing can be used.
    """

    spec["materials"] = normalize_materials(spec.get("materials", []))

    name = spec.get("name") or spec.get("category") or ""
    color = spec.get("color") or ""
    mats = " ".join(m.get("name", "") for m in spec["materials"])

    base_query = f"{name} {color} {mats}".strip()
    intent = parse_intent(base_query or name)

    # synonym-expanded query
    cat = (spec.get("category") or "").lower()
    syns = CATEGORY_SYNS.get(cat, [cat] if cat else [])
    expanded_query = " ".join(syns + [name, color, mats])

    if DEBUG:
        print(f"🔎 Catalog search query: {expanded_query or base_query}")

    cands = hybrid_search(expanded_query or base_query, faiss_store, bm25_retriever, k=12)
    cands = metadata_filter(cands, intent)

    # HARD KEYWORD FALLBACK if vector search fails
    if not cands:
        if DEBUG:
            print("⚠ No FAISS/BM25 match; using hard keyword fallback.")
        keywords = [
            name.lower(),
            cat,
            *name.lower().split(),
        ]
        strong_hits = []
        for doc in all_chunks:
            text = doc.page_content.lower()
            if any(kw and kw in text for kw in keywords):
                strong_hits.append(doc)
        if strong_hits:
            if DEBUG:
                print("⚡ Hard keyword match hit file:", strong_hits[0].metadata.get("source_file"))
            cands = strong_hits[:3]
        else:
            if DEBUG:
                print("❌ Hard keyword fallback failed.")
            return None

    d = cands[0]
    context = d.page_content[:1500]

    # 1) LLM-based extraction; keep only items with a non-zero price
    ext = extract_items_via_llm(name, context, max_items=1)
    items = [
        it for it in ext.get("items", [])
        if it.get("price") not in (None, "", 0, 0.0)
    ]

    # 2) If LLM failed → regex-based extraction
    if not items:
        rb = extract_items_rule_based(context, intent, max_items=1)
        items = [
            it for it in rb
            if it.get("price") not in (None, "", 0, 0.0)
        ]

    if not items:
        return None

    it = items[0]
    qty = int(spec.get("qty") or 1)

    dims_txt = None
    dims = spec.get("dimensions_cm", {}) or {}
    if it.get("dimensions"):
        dims_txt = it["dimensions"]
    else:
        parts = []
        if "diameter" in dims:
            parts.append(f'{dims["diameter"]}Ø cm')
            if "h_min" in dims and "h_max" in dims:
                parts.append(f'{dims["h_min"]}-{dims["h_max"]}H cm')
            elif "h" in dims:
                parts.append(f'{dims["h"]}H cm')
            dims_txt = "; ".join(parts)
        else:
            if "w" in dims:
                parts.append(f'{dims["w"]}W')
            if "d" in dims:
                parts.append(f'{dims["d"]}D')
            if "h" in dims:
                parts.append(f'{dims["h"]}H')
            if parts:
                dims_txt = " x ".join(parts) + " (cm)"

    materials_list = " / ".join(
        sorted({m["name"] for m in spec["materials"] if m.get("name")})
    )

    line_total = float(it["price"])
    unit_est = line_total / max(1, qty)

    return {
        "pos": 0,
        "qty": qty,
        "unit": "pc",
        "name": (it.get("name") or name or "Item").strip(),
        "material": materials_list or it.get("material"),
        "dimensions": dims_txt,
        "brand": it.get("brand"),
        "description": it.get("description") or (spec.get("color") or "Custom build per customer specification."),
        "price": round(line_total, 2),
        "unit_price_est": round(unit_est, 2),
        "currency": it.get("currency") or "USD",
    }


# ============================================================
# Excel pricing
# ============================================================

REQUIRED_COLS = {"material_name", "unit", "unit_price_usd"}


def autodetect_sheet(path: str) -> str:
    xl = pd.ExcelFile(path)
    name = EXCEL_SHEET or xl.sheet_names[0]
    print(f"📄 Loaded sheet: {name}")
    return name


def load_material_costs_xlsx(path=COST_BOOK_PATH, sheet: Optional[str] = None):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Cost book not found at '{path}'.")

    if sheet is None:
        sheet = autodetect_sheet(path)

    df = pd.read_excel(path, sheet_name=sheet).fillna("")

    missing = REQUIRED_COLS - set(df.columns)
    if missing:
        raise ValueError(f"Cost sheet missing required columns: {', '.join(sorted(missing))}")

    df["material_name_norm"] = df["material_name"].astype(str).str.strip().str.lower()
    df["unit_norm"] = df["unit"].astype(str).str.strip().str.lower()

    def _num(col):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
        else:
            df[col] = float("nan")

    _num("unit_price_usd")
    _num("density_kg_per_m3")
    _num("thickness_mm")

    price_map = {}
    for _, row in df.iterrows():
        mat = row["material_name_norm"]
        unit = row["unit_norm"]
        price = row["unit_price_usd"]
        if pd.notna(price):
            price_map[f"{mat}|{unit}"] = float(price)

    material_to_units: Dict[str, Dict[str, float]] = {}
    for _, row in df.iterrows():
        mat = row["material_name_norm"]
        unit = row["unit_norm"]
        price = row["unit_price_usd"]
        if pd.notna(price):
            material_to_units.setdefault(mat, {})[unit] = float(price)

    allowed_materials = sorted(df["material_name_norm"].unique().tolist())
    return price_map, material_to_units, allowed_materials, df


def adjusted_unit_price(category: str, raw_unit_cost: float) -> float:
    base = raw_unit_cost * WASTAGE_FACTOR
    floor = CATEGORY_MIN_USD.get((category or "").lower(), GENERIC_MIN_USD)
    return max(base, floor)


# ============================================================
# GPT-4o-based dimension pricing using Excel rows (STRICT FORMULA)
# ============================================================

def build_price_table_from_df(df: pd.DataFrame) -> List[Dict[str, Any]]:
    out = []
    for _, row in df.iterrows():
        rec = {}
        for c in df.columns:
            v = row[c]
            if isinstance(v, float) and (v != v):  # NaN
                v = ""
            rec[c] = v
        out.append(rec)
    return out


def llm_compute_prices_for_bom(
    items_bom: List[Dict[str, Any]],
    price_table_rows: List[Dict[str, Any]],
    wastage_factor: float,
    category_min_usd: Dict[str, float],
    generic_min_usd: float,
) -> Optional[List[Dict[str, Any]]]:
    """
    STRICT formula mode:
    GPT-4o MUST:
      - pick a matching material row from materials_table
      - read density_kg_per_m3 and unit_price_usd
      - compute:
          volume_m3   = (w/100) * (d/100) * (h/100)
          mass_kg     = volume_m3 * density_kg_per_m3
          material_cost = mass_kg * unit_price_usd
          gross_cost  = material_cost * WASTAGE_FACTOR
          base_floor  = CATEGORY_MIN_USD[category] if present else GENERIC_MIN_USD
          unit_price_est = max(gross_cost, base_floor)
          price        = unit_price_est * qty
      - If it truly cannot compute, it MUST set unit_price_est = -1 and price = -1
        (never 0).
    """

    # Prepare a compact materials table for GPT.
    materials_table = []
    for row in price_table_rows:
        mat = str(row.get("material_name_norm", "")).strip().lower()
        unit = str(row.get("unit_norm", "")).strip().lower()
        if not mat or not unit:
            continue
        materials_table.append({
            "material_name": mat,
            "unit": unit,
            "unit_price_usd": float(row.get("unit_price_usd") or 0),
            "density_kg_per_m3": float(row.get("density_kg_per_m3") or 0),
            "thickness_mm": float(row.get("thickness_mm") or 0),
        })

    # Compress BOM for GPT (we only need what's relevant for pricing)
    bom_minimal = []
    for it in items_bom:
        dims = it.get("dimensions_cm") or {}
        mats = [(m.get("name") or "").strip().lower() for m in it.get("materials", [])]
        bom_minimal.append({
            "name": it.get("name") or "",
            "category": (it.get("category") or "").lower(),
            "qty": int(it.get("qty") or 1),
            "dimensions_cm": {
                "w": dims.get("w"),
                "d": dims.get("d"),
                "h": dims.get("h"),
            },
            "materials": mats,
        })

    system = (
        "You are a STRICT pricing calculator.\n"
        "You MUST use ONLY the given formula and the materials_table.\n"
        "For each item in 'items':\n"
        " 1) Choose ONE best material_name from item.materials that exists in materials_table.\n"
        " 2) From materials_table, read unit, unit_price_usd, density_kg_per_m3.\n"
        " 3) Use this EXACT formula (do not change it):\n"
        "      volume_m3   = (w/100) * (d/100) * (h/100)\n"
        "      mass_kg     = volume_m3 * density_kg_per_m3\n"
        "      material_cost = mass_kg * unit_price_usd\n"
        "      gross_cost  = material_cost * WASTAGE_FACTOR\n"
        "      base_floor  = CATEGORY_MIN_USD[category] if present else GENERIC_MIN_USD\n"
        "      unit_price_est = max(gross_cost, base_floor)\n"
        "      price = unit_price_est * qty\n"
        " 4) If dimensions are missing or no material can be found in materials_table,\n"
        "    you MUST set unit_price_est = -1 and price = -1 (not 0).\n"
        "Return ONLY JSON with an 'items' array, each item having at least:\n"
        "  name, category, qty, chosen_material, unit_price_est, price\n"
    )

    payload = {
        "items": bom_minimal,
        "materials_table": materials_table,
        "WASTAGE_FACTOR": wastage_factor,
        "CATEGORY_MIN_USD": category_min_usd,
        "GENERIC_MIN_USD": generic_min_usd,
    }

    raw = gpt_chat(
        [
            {"role": "system", "content": system},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ],
        json_mode=True,
    )

    obj = extract_json_object(raw)
    if not obj or not isinstance(obj.get("items"), list):
        if DEBUG:
            print("⚠ GPT-4o pricing parse failed:", (raw or "")[:300])
        return None

    return obj["items"]


# ============================================================
# Material choice helper for user
# ============================================================

def choose_pricing_material_for_spec(spec: Dict[str, Any],
                                     material_to_units: Dict[str, Dict[str, float]]):
    """
    Look at spec['materials'], find which ones exist in Excel.
    - If 0: do nothing (fallback later).
    - If 1: auto-select.
    - If >1: ask the user which material to use.
    After this, spec['materials'] will contain only the chosen material.
    """
    materials = normalize_materials(spec.get("materials", []))
    known = [m["name"] for m in materials if m["name"] in material_to_units]

    if not known:
        if DEBUG:
            print("ℹ No Excel-known materials in spec; geometry/LLM will try best guess later.")
        return

    if len(known) == 1:
        chosen = known[0]
        print(f"ℹ Auto-selecting material '{chosen}' for pricing (only Excel-known).")
        spec["materials"] = [{"name": chosen, "unit": "kg", "quantity": 1.0}]
        return

    print("\nMultiple materials detected for pricing:")
    for idx, name in enumerate(known, start=1):
        print(f"  {idx}) {name}")

    try:
        raw = input(f"👉 Which material should be used for pricing? [1-{len(known)}] (default 1): ").strip()
    except EOFError:
        raw = ""

    if not raw:
        choice_idx = 0
    else:
        try:
            choice_idx = max(0, min(len(known) - 1, int(raw) - 1))
        except Exception:
            choice_idx = 0

    chosen = known[choice_idx]
    print(f"✅ Using material '{chosen}' for pricing.")
    spec["materials"] = [{"name": chosen, "unit": "kg", "quantity": 1.0}]

# def infer_missing_dimensions(spec: Dict[str, Any]) -> None:
#     """
#     Infer missing geometric dimensions based on furniture category.
#     This prevents pricing failure when the user provides partial dimensions.
#     """
#     dims = spec.get("dimensions_cm") or {}
#     category = (spec.get("category") or "").lower()

#     # Tables / side tables / desks → assume square footprint if depth missing
#     if category in {"table", "desk", "nightstand", "side table"}:
#         if dims.get("w") and not dims.get("d"):
#             dims["d"] = dims["w"]

#     # Stools / lamps → round or compact objects
#     if category in {"stool", "lamp"}:
#         if dims.get("w") and not dims.get("d"):
#             dims["d"] = dims["w"]

#     spec["dimensions_cm"] = dims


# ============================================================
# Deterministic geometry fallback
# ============================================================

def geometry_price_from_excel(
    spec: Dict[str, Any],
    df: pd.DataFrame,
    material_to_units: Dict[str, Dict[str, float]],
) -> float:
    """
    Fully deterministic geometric pricing from Excel, used only if GPT gives invalid price.
    Uses:
      volume_m3   = (w/100) * (d/100) * (h/100)
      mass_kg     = volume_m3 * density_kg_per_m3
      cost        = mass_kg * unit_price_usd (if unit is 'kg')
                    or volume_m3 * unit_price_usd (if unit is 'm3' or 'm³')
    """

    # # NEW: infer missing dimensions before validation
    # infer_missing_dimensions(spec)

    dims = spec.get("dimensions_cm") or {}
    if not all(k in dims and isinstance(dims[k], (int, float)) for k in ("w", "d", "h")):
        if DEBUG:
            print(f"❌ Geometry pricing FAILED: dimensions missing for '{spec.get('name')}' → dims={dims}")
    return 0.0


    # Pick first material that exists in Excel
    materials = spec.get("materials") or []
    material_name = None
    for m in materials:
        n = (m.get("name") or "").strip().lower()
        if not n:
            continue
        if n in material_to_units:
            material_name = n
            break

    if not material_name:
        if DEBUG:
            print(f"❌ Geometry pricing FAILED: no Excel-known material for '{spec.get('name')}'. materials={materials}")
        return 0.0

    rows = df[df["material_name_norm"] == material_name]
    if rows.empty:
        if DEBUG:
            print(f"❌ Geometry pricing FAILED: Excel row not found for material '{material_name}'")
        return 0.0

    row = rows.iloc[0]
    unit = str(row["unit_norm"]).lower()
    price = float(row.get("unit_price_usd") or 0)
    density = float(row.get("density_kg_per_m3") or 0)

    # Compute volume
    w = float(dims["w"]) / 100.0
    d = float(dims["d"]) / 100.0
    h = float(dims["h"]) / 100.0
    volume_m3 = w * d * h

    if unit == "kg" and density > 0:
        mass_kg = volume_m3 * density
        raw_cost = mass_kg * price
    elif unit in ("m3", "m³"):
        raw_cost = volume_m3 * price
        mass_kg = 0.0
    else:
        if DEBUG:
            print(f"❌ Geometry pricing FAILED: unsupported unit '{unit}' for material '{material_name}'")
        return 0.0

    if DEBUG:
        print("📐 Geometry pricing for:", spec.get("name"))
        print(f"   Material        = {material_name}")
        print(f"   dims (cm)       = {dims}")
        print(f"   volume_m3       = {volume_m3}")
        print(f"   density_kg_m3   = {density}")
        print(f"   mass_kg         = {mass_kg}")
        print(f"   unit_price_usd  = {price}")
        print(f"   raw_cost (1 pc) = {raw_cost}")

    return max(raw_cost, 0.0)


def build_priced_items_from_bom_llm(
    items_bom: List[Dict[str, Any]],
    price_map: Dict[str, float],
    material_to_units: Dict[str, Dict[str, float]],
    df: Optional[pd.DataFrame] = None,
) -> List[Dict[str, Any]]:

    df = df if df is not None else pd.DataFrame()
    price_table = build_price_table_from_df(df)
    llm_prices = llm_compute_prices_for_bom(
        items_bom,
        price_table,
        WASTAGE_FACTOR,
        CATEGORY_MIN_USD,
        GENERIC_MIN_USD,
    )

    # Index LLM prices by name/category (lowercased)
    idx: Dict[str, Dict[str, Any]] = {}
    if llm_prices:
        for it in llm_prices:
            key = (it.get("name") or it.get("category") or "").strip().lower()
            if key:
                idx[key] = it

    out: List[Dict[str, Any]] = []

    def dim_text(spec: Dict[str, Any]):
        dims = spec.get("dimensions_cm", {}) or {}
        if not dims:
            return None
        parts = []
        if "w" in dims:
            parts.append(f'{dims["w"]}W')
        if "d" in dims:
            parts.append(f'{dims["d"]}D')
        if "h" in dims:
            parts.append(f'{dims["h"]}H')
        return " x ".join(parts) + " (cm)" if parts else None

    for spec in items_bom:
        spec["materials"] = normalize_materials(spec.get("materials", []))

        # # NEW: ensure dimensions are usable before LLM / geometry pricing
        # infer_missing_dimensions(spec)

        key = (spec.get("name") or spec.get("category") or "").strip()
        k = key.lower()
        qty = int(spec.get("qty") or 1)
        if qty < 1:
            qty = 1

        materials_list = " / ".join(
            sorted({m["name"] for m in spec["materials"] if m.get("name")})
        )

        unit_est: Optional[float] = None
        line_total: Optional[float] = None

        # 1) Use LLM price if available and valid
        hit = idx.get(k)
        if hit:
            unit_est = _to_float(hit.get("unit_price_est"))
            line_total = _to_float(hit.get("price"))

            # 1b) Reject GPT hallucinated "category-minimum" fallback outputs
            floor = CATEGORY_MIN_USD.get((spec.get("category") or "").lower(), GENERIC_MIN_USD)

            # If GPT returns EXACT category-minimum pricing → ignore GPT
            if unit_est == floor or line_total == floor or line_total == floor * qty:
                if DEBUG:
                    print(f"⚠ GPT returned category-minimum fallback for '{key}'. Rejecting LLM price.")
                unit_est = None
                line_total = None
                


        # 2) If GPT failed OR returned invalid → deterministic geometric fallback
        if (unit_est is None or unit_est <= 0) or (line_total is None or line_total <= 0):
            if DEBUG:
                print(f"⚠ GPT price invalid or missing for '{key}', falling back to geometric Excel pricing.")
            raw_cost = geometry_price_from_excel(spec, df, material_to_units)

            if raw_cost <= 0:
                # Total failure: skip item; caller will treat as unavailable.
                if DEBUG:
                    print(f"❌ Geometry pricing also failed for '{key}'. No price will be computed.")
                continue

            base = raw_cost * WASTAGE_FACTOR
            floor = CATEGORY_MIN_USD.get((spec.get("category") or "").lower(), GENERIC_MIN_USD)
            unit_est = max(base, floor)
            line_total = unit_est * qty
        else:
            # Safety: enforce category minimum even if GPT gave smaller
            floor = CATEGORY_MIN_USD.get((spec.get("category") or "").lower(), GENERIC_MIN_USD)
            if unit_est < floor:
                if DEBUG:
                    print(f"⚠ GPT unit price below category minimum for '{key}', raising to floor.")
                unit_est = floor
                line_total = unit_est * qty

        print(f"✅ Computed price for '{key}': {line_total}")

        out.append(
            {
                "pos": 0,
                "qty": qty,
                "unit": "pc",
                "name": key.strip().title() or "Custom Item",
                "material": materials_list or None,
                "dimensions": dim_text(spec),
                "brand": None,
                "description": (spec.get("color") or "Custom build per customer specification."),
                "price": float(round(line_total, 2)),
                "unit_price_est": float(round(unit_est, 2)),
                "currency": "USD",
            }
        )

    return out


def build_priced_items_from_bom(
    items_bom: List[Dict[str, Any]],
    price_map,
    material_to_units,
    df=None,
) -> List[Dict[str, Any]]:

    return build_priced_items_from_bom_llm(items_bom, price_map, material_to_units, df=df)


# ============================================================
# Dimension helpers
# ============================================================

def extract_dimensions_from_note(note: str) -> List[Dict[str, float]]:
    """
    Extract all triples like:
        84×42×38 cm
        84 x 42 x 38 cm
        830 x 420 x 380 mm
    Returns a list of dicts:
        [{"w": 84, "d": 42, "h": 38}, ...]
    Order of triples is assumed to match order of furniture items in the note.
    """
    text = note.lower().replace("×", "x")
    pattern = re.compile(r"(\d{2,4})\s*x\s*(\d{2,4})\s*x\s*(\d{2,4})\s*(cm|mm)", re.IGNORECASE)
    dims_list: List[Dict[str, float]] = []

    for match in pattern.finditer(text):
        a = float(match.group(1))
        b = float(match.group(2))
        c = float(match.group(3))
        unit = match.group(4).lower()

        # Convert to cm
        if unit == "cm":
            w, d, h = a, b, c
        else:  # mm
            w, d, h = a / 10.0, b / 10.0, c / 10.0

        dims_list.append({"w": w, "d": d, "h": h})

    if DEBUG:
        print(f"📏 Extracted {len(dims_list)} dimension triple(s) from note: {dims_list}")

    return dims_list


# ============================================================
# PDF Builder
# ============================================================

def currency_symbol(cur: str) -> str:
    return {"USD": "$", "EUR": "€", "GBP": "£", "INR": "₹"}.get((cur or "USD").upper(), "$")


def build_and_render_offer_pdf(
    offer_id,
    customer_name,
    customer_no,
    items,
    vat_rate=0.0,
    default_currency="USD",
    filename="offer.pdf",
):
    W, H = 595, 842  # A4
    LM, TM, RM, BM = 36, 36, 36, 36
    y = TM
    line = 16
    fs_h1, fs_h2, fs, fs_small = 18, 12, 11, 10

    sym = currency_symbol(items[0].get("currency") if items else default_currency)
    today = datetime.now().strftime("%d.%m.%Y")

    col_pos = LM
    col_qty = col_pos + 40
    col_desc = col_qty + 44
    col_dim = col_desc + 240
    col_price = W - RM

    def draw_text(page, x, y, text, size=fs):
        page.insert_text(fitz.Point(x, y), text, fontsize=size, color=(0, 0, 0))

    def draw_right(page, x_right, y, text, size=fs):
        rect = fitz.Rect(LM, y - 12, x_right, y + 20)
        try:
            page.insert_textbox(rect, text, fontsize=size, align=fitz.TEXT_ALIGN_RIGHT)
        except TypeError:
            page.insert_text(
                fitz.Point(x_right - len(text) * 6, y),
                text,
                fontsize=size,
                color=(0, 0, 0),
            )

    def wrap_to_width(text, max_width_pt):
        if not text:
            return []
        approx_char = int(max_width_pt / 6.0)
        words = text.split()
        out, cur = [], ""
        for w in words:
            cand = (cur + " " + w).strip()
            if len(cand) > approx_char:
                if cur:
                    out.append(cur)
                cur = w
            else:
                cur = cand
        if cur:
            out.append(cur)
        return out

    def fmt_price(amount):
        if amount is None:
            return "TBD"
        return f"{sym}{amount:,.2f}"

    doc = fitz.open()
    page = doc.new_page(width=W, height=H)

    # Header
    draw_text(page, LM, y, f"Offer ID: {offer_id}", fs_h1)
    y += line * 1.6
    draw_text(page, LM, y, f"Customer: {customer_name}", fs_h2)
    y += line
    if customer_no:
        draw_text(page, LM, y, f"Customer No.: {customer_no}", fs_h2)
        y += line
    draw_text(page, LM, y, f"Date: {today}", fs_h2)
    y += line * 1.4
    draw_text(
        page,
        LM,
        y,
        "We are pleased to present you with an offer for the following items:",
        fs,
    )
    y += line * 1.3

    # Table header
    page.draw_rect(
        fitz.Rect(LM, y - 10, W - RM, y - 9),
        color=(0, 0, 0),
        fill=(0, 0, 0),
    )
    draw_text(page, col_pos, y, "Pos", fs_small)
    draw_text(page, col_qty, y, "Qty", fs_small)
    draw_text(page, col_desc, y, "Description", fs_small)
    draw_text(page, col_dim, y, "Dimensions", fs_small)
    draw_right(page, col_price, y, "Price", fs_small)
    y += line

    net = 0.0

    for idx, it in enumerate(items, 1):
        pos = f"{idx:03}"
        qty = int(it.get("qty", 1))
        unit = it.get("unit", "pc")
        name = (it.get("name") or "Item").strip()
        material = it.get("material")
        dims_txt = it.get("dimensions") or ""
        brand = it.get("brand")
        desc = it.get("description") or ""
        line_total = it.get("price")
        unit_est = it.get("unit_price_est")

        desc_lines = [name]
        if material:
            desc_lines.append(f"Material: {material}")
        if brand:
            desc_lines.append(f"Brand: {brand}")
        if desc:
            desc_lines.append(desc)
        if unit_est is not None:
            desc_lines.append(
                f"Pricing: {fmt_price(unit_est)} × Qty {qty} = {fmt_price(line_total)}"
            )

        wrapped_desc = []
        for t in desc_lines:
            wrapped_desc.extend(wrap_to_width(t, (col_dim - 10) - col_desc))

        wrapped_dim = wrap_to_width(
            dims_txt, (col_price - 20) - col_dim
        ) if dims_txt else []

        row_lines = max(1, max(len(wrapped_desc), len(wrapped_dim)))

        draw_text(page, col_pos, y, pos)
        draw_text(page, col_qty, y, str(qty))
        draw_text(page, col_qty, y + line * 0.9, unit, fs_small)

        if wrapped_desc:
            draw_text(page, col_desc, y, wrapped_desc[0])
        else:
            draw_text(page, col_desc, y, name)

        if wrapped_dim:
            draw_text(page, col_dim, y, wrapped_dim[0])

        draw_right(page, col_price, y, fmt_price(line_total))

        for i in range(1, row_lines):
            if i < len(wrapped_desc):
                draw_text(page, col_desc, y + i * line, wrapped_desc[i])
            if i < len(wrapped_dim):
                draw_text(page, col_dim, y + i * line, wrapped_dim[i])

        y += row_lines * line + 6
        page.draw_rect(
            fitz.Rect(LM, y - 6, W - RM, y - 5),
            color=(0.85, 0.85, 0.85),
            fill=(0.85, 0.85, 0.85),
        )
        y += 4

        if isinstance(line_total, (int, float)):
            net += float(line_total)

        if y > H - BM - 200:
            page = doc.new_page(width=W, height=H)
            y = TM

    # Totals
    y += line * 1.5
    vat = net * vat_rate
    total = net + vat
    draw_right(page, col_price, y, f"Net price: {fmt_price(net if net else None)}")
    y += line * 1.2
    draw_right(
        page,
        col_price,
        y,
        f"VAT ({int(vat_rate * 100)}%): {fmt_price(vat if net else None)}",
    )
    y += line * 1.2
    draw_right(
        page,
        col_price,
        y,
        f"Total cost of the order: {fmt_price(total if net else None)}",
    )
    y += line * 1.5

    for t in [
        "- Offer valid for 8 weeks",
        "- 40% advance payment due within 8 days",
        "- Balance due in 8 weeks",
    ]:
        draw_text(page, LM, y, t, fs)
        y += line

    y += line
    draw_text(page, LM, y, "Best regards,", fs)
    y += line
    draw_text(page, LM, y, "XYZ", fs)
    y += line

    doc.save(filename)
    doc.close()
    print(f"✅ PDF offer saved to: {filename}")


# ----------------------------- #
# MAIN SCRIPT
# ----------------------------- #

if __name__ == "__main__":
    print(f">>> RUNNING FILE: {__file__}")
    user_query = input("Paste the mobilier / furniture note / request: ").strip()

    # Try to parse customer name from note
    m = re.search(r"customer\s+([A-Z][a-zA-Z\-]+)", user_query)
    if m:
        customer_name = m.group(1).strip().title()
    else:
        customer_name = input("Enter customer name: ").strip().title()
        if not customer_name:
            print("❌ Customer name is required to generate the offer.")
            raise SystemExit(0)

    # 1) Load Excel cost book
    price_map, material_to_units, allowed_materials, df_cost = load_material_costs_xlsx(
        COST_BOOK_PATH, EXCEL_SHEET
    )

    # 2) Load catalog PDFs + vector stores
    chunked_docs, full_docs = load_offer_documents("offers")
    faiss_store, bm25_retriever = create_vectorstores(chunked_docs)

    # 3) Parse ALL items from the note
    bom_items = get_bom_from_gpt5(user_query, allowed_materials)
    if not bom_items:
        print("❌ BOM extraction failed. Cannot continue.")
        print(DECLINE_MSG)
        raise SystemExit(0)

    # 3a) Inject numeric dimensions from note into BOM (by order)
    note_dims_list = extract_dimensions_from_note(user_query)
    for spec, dims in zip(bom_items, note_dims_list):
        spec["dimensions_cm"] = dims
        if DEBUG:
            print(f"📐 Injected dimensions into BOM item '{spec.get('name')}': {dims}")

    # # 3b) Sanity-check BOM categories and names (anti-hallucination)
    # for it in bom_items:
    #     cat = (it.get("category") or "").lower()
    #     name = (it.get("name") or "").lower()
    #     if cat and cat not in BOM_ALLOWED_CATEGORIES:
    #         print(f"❌ Invalid category hallucinated in BOM: {cat}")
    #         raise SystemExit("Stopping due to hallucinated item type.")
    #     if cat and name and cat not in name:
    #         # e.g., category "bed" but name doesn't contain "bed"
    #         print(f"❌ Name-category mismatch in BOM: name='{name}', category='{cat}'")
    #         raise SystemExit("Stopping due to hallucination in name/category.")

    # 4) For each item: catalog → ask user → Excel (LLM strict formula + geometry) → decline
    final_items: List[Dict[str, Any]] = []
    unavailable = False

    for idx, spec in enumerate(bom_items, start=1):
        spec["materials"] = normalize_materials(spec.get("materials", []))
        print("\n-----------------------------")
        print(f"Processing item {idx}: {spec.get('name')} (category: {spec.get('category')})")

        # Catalog search
        cat_item = catalog_best_item_for_spec(
            spec, faiss_store, bm25_retriever, chunked_docs, full_docs
        )

        if cat_item:
            print("\n📦 Found a similar catalog item:")
            print(f"  Name      : {cat_item['name']}")
            if cat_item.get("material"):
                print(f"  Material  : {cat_item['material']}")
            if cat_item.get("dimensions"):
                print(f"  Dimensions: {cat_item['dimensions']}")
            print(f"  Price     : {cat_item['price']} {cat_item.get('currency', 'USD')}")
            choice = input("👉 Do you want to use this retrieved catalog item? [y/N]: ").strip().lower()
            if choice.startswith("y"):
                final_items.append(cat_item)
                continue  # go to next BOM item
            else:
                print("ℹ You rejected the catalog item. Falling back to Excel + LLM-based pricing.")

        # Ask user to choose material if multiple Excel-known
        choose_pricing_material_for_spec(spec, material_to_units)

        # Excel + LLM strict-formula pricing (with deterministic fallback)
        priced_list = build_priced_items_from_bom(
            [spec], price_map, material_to_units, df=df_cost
        )

        if priced_list and priced_list[0].get("price", 0) > 0:
            final_items.extend(priced_list)
            continue

        # # Neither catalog nor Excel pricing succeeded → item unavailable
        # unavailable = True
        # break
        # Neither catalog nor Excel pricing succeeded → mark this item unavailable but CONTINUE
        print(f"⚠ Item unavailable: {spec.get('name')}. Skipping this item and continuing.")
        continue

    # if unavailable or not final_items:
    #     print(DECLINE_ITEM_MSG)
    #     raise SystemExit(0)
    # Only decline if NOTHING could be offered
    if not final_items:
        print(DECLINE_ITEM_MSG)
        raise SystemExit(0)


    # 6) Assign positions
    for i, it in enumerate(final_items, 1):
        it["pos"] = i

    # 7) Create output folder
    out_dir = os.path.join("generated_offers", "fhgenie4o")
    os.makedirs(out_dir, exist_ok=True)

    offer_id = "OFFER_" + datetime.now().strftime("%Y%m%d") + "_" + str(uuid.uuid4())[:4].upper()
    output_file = os.path.join(out_dir, f"{offer_id}.pdf")

    # 8) Render PDF
    build_and_render_offer_pdf(
        offer_id=offer_id,
        customer_name=customer_name,
        customer_no="",
        items=final_items,
        vat_rate=0.00,
        default_currency="USD",
        filename=output_file,
    )

    print(f"🎉 Offer successfully generated: {output_file}")
