"""Splits an annual report into sections and passages, stores them once, and searches them.

Search is BM25 (exact, light enough for a 512 MB server). Questions in other languages are
translated by the language model when one is configured, otherwise by a finance glossary.
"""
from __future__ import annotations

import json
import math
import re
import threading
import unicodedata
from collections import Counter, OrderedDict

from engine.store import store

SECTIONS_10K = {
    "1": "Business", "1A": "Risk Factors", "1B": "Unresolved Staff Comments", "1C": "Cybersecurity", "2": "Properties", "3": "Legal Proceedings", "4": "Mine Safety",
    "5": "Market for Common Equity", "6": "Reserved", "7": "MD&A", "7A": "Market Risk", "8": "Financial Statements", "9": "Accounting Disagreements", "9A": "Controls and Procedures",
    "9B": "Other Information", "9C": "Foreign Jurisdictions", "10": "Directors and Governance", "11": "Executive Compensation", "12": "Security Ownership", "13": "Related Transactions", "14": "Accountant Fees", "15": "Exhibits", "16": "Summary",
}
SECTIONS_20F = {
    "1": "Directors and Advisers", "2": "Offer Statistics", "3": "Key Information and Risk Factors", "4": "Information on the Company", "4A": "Unresolved Staff Comments", "5": "Operating and Financial Review",
    "6": "Directors and Employees", "7": "Major Shareholders", "8": "Financial Information", "9": "Offer and Listing", "10": "Additional Information", "11": "Market Risk", "12": "Securities Description",
    "13": "Defaults", "14": "Modifications to Rights", "15": "Controls and Procedures", "16": "Governance and Fees", "17": "Financial Statements", "18": "Financial Statements", "19": "Exhibits",
}
_HEAD = re.compile(r"^item\s*\|?\s*(\d{1,2}[a-c]?)\s*[.:|\-–—]?(?=\s|$|\|)(.*)$", re.I)


def split_sections(text: str, form: str) -> list[tuple[str, str]]:
    """A heading appears in the table of contents and again in the body; the longest occurrence wins."""
    names = SECTIONS_20F if form == "20-F" else SECTIONS_10K
    lines, marks = text.split("\n"), []
    for i, ln in enumerate(lines):
        m = _HEAD.match(ln)
        if m and len(ln) < 220 and m.group(1).upper() in names:
            marks.append((i, m.group(1).upper()))
    if not marks:
        return [("Full report", text)]
    best: dict[str, tuple[int, int, int]] = {}
    for k, (i, item) in enumerate(marks):
        end = marks[k + 1][0] if k + 1 < len(marks) else len(lines)
        size = sum(len(x) for x in lines[i:end])
        if item not in best or size > best[item][0]:
            best[item] = (size, i, end)
    out = [(f"Item {it} - {names[it]}", "\n".join(lines[a:b])) for it, (_, a, b) in sorted(best.items(), key=lambda x: x[1][1])]
    # Text between a discarded heading and the next kept one still belongs to the report.
    used = [False] * len(lines)
    for _, a, b in best.values():
        used[a:b] = [True] * (b - a)
    rest = "\n".join(x for x, u in zip(lines, used) if not u)
    return ([("Cover and other", rest)] if len(rest) > 400 else []) + out


def chunk_report(text: str, form: str, size: int = 1500, overlap: int = 200) -> list[dict]:
    chunks = []
    for section, body in split_sections(text, form):
        units = []
        for ln in body.split("\n"):
            while len(ln) > size:
                cut = max(ln.rfind(". ", 0, size), ln.rfind(" | ", 0, size), size // 2)
                units.append(ln[: cut + 1].strip())
                ln = ln[cut + 1 :].strip()
            if ln:
                units.append(ln)
        buf: list[str] = []
        for u in units:
            if buf and sum(map(len, buf)) + len(u) > size:
                chunks.append({"section": section, "text": "\n".join(buf)})
                tail, n = [], 0
                for x in reversed(buf):
                    if n + len(x) > overlap:
                        break
                    tail.insert(0, x)
                    n += len(x)
                buf = tail
            buf.append(u)
        if buf:
            chunks.append({"section": section, "text": "\n".join(buf)})
    for i, c in enumerate(chunks, 1):
        c["id"] = i
    return chunks


# --------------------------------------------------------------------------- search
STOP = set("a an and are as at be been but by did do does for from had has have how if in into is it its of on or our s such than that the their there these this to was we were what when which who why will with would company much many".split())


def tokens(text: str) -> list[str]:
    out = []
    for w in re.findall(r"[a-z]+(?:&[a-z]+)?|\d+(?:[.,]\d+)*", text.lower()):
        if w in STOP:
            continue
        if w[0].isalpha() and len(w) > 4:
            for suf in ("ations", "ation", "ings", "ing", "ies", "ed", "es", "s"):
                if w.endswith(suf) and len(w) - len(suf) >= 4:
                    w = w[: -len(suf)]
                    break
            w = w.rstrip("e")
        out.append(w)
    return out


# stem in the reader's language -> English search words
GLOSSARY = {
    "gelir hasilat umsatz erlos ingreso revenu chiffre receita ricav выручк доход ايراد 收入 营收": "revenue net sales",
    "kar kâr gewinn benefici benefice bénéfice lucro utile прибыл ربح ارباح 利润": "net income profit earnings",
    "marj marge margen margem margin маржа هامش 毛利": "gross margin",
    "brut brutto bruto brute валов اجمالي 毛": "gross",
    "risk riesgo risque risco rischi риск مخاطر 风险": "risk factors",
    "nakit bargeld cashflow liquid efectivo liquidez tresorerie trésorerie caixa денежн ликвидн نقد سيولة 现金 流动性": "cash flow liquidity",
    "borc borç schuld deuda dette divida dívida debit долг ديون 债务": "debt notes obligations",
    "rekabet wettbewerb competencia concurrence concorr конкурен منافس 竞争": "competition competitors",
    "tedarik lieferkette suministro approvisionnement fournisseur fornec forn поставк توريد 供应": "supply chain suppliers manufacturing",
    "stok envanter lagerbest inventario stock estoque запас مخزون 库存": "inventory",
    "arge ar-ge forschung investigacion recherche pesquisa ricerca исследован بحث 研发": "research and development",
    "calisan çalışan personel mitarbeiter emplead employe funcionari dipendenti сотрудник موظف 员工": "employees human capital",
    "temettu temettü dividend dividendo дивиденд توزيعات 股息": "dividends",
    "geri alim gerialim rückkauf ruckkauf recompra rachat выкуп 回购": "share repurchase",
    "ihracat export exporta экспорт تصدير 出口": "export controls restrictions",
    "vergi steuer impuesto impot impôt imposto налог ضريب 税": "income taxes",
    "dava rechtsstreit litigio demanda litige processo судебн دعو 诉讼": "legal proceedings litigation",
    "siber cyber ciber кибер سيبران 网络安全": "cybersecurity",
    "musteri müşteri kunde cliente client клиент عملاء 客户": "customers",
    "buyu büyü wachstum crecim croissance crescim crescita рост نمو 增长": "growth increase",
    "dus düş azal ruckgang rückgang disminu baisse queda diminu сниж انخفاض 下降": "decrease decline",
    "gider kosten gasto depense dépense despesa costi расход مصروف نفقات 费用": "operating expenses costs",
    "yatirim yatırım investition inversion investissement investimento инвестиц استثمار 投资": "capital expenditures investments",
    "kur wahrung währung divisa devise cambio câmbio валют عملة 汇率": "foreign currency exchange rates",
    "urun ürün produkt producto produit produto продукт منتج 产品": "products",
    "segment bolum bölüm geschaftsbereich сегмент قطاع 分部": "segments",
    "hedef strateji ziel objetivo strategi estrateg стратег استراتيج 战略": "strategy",
}


def fold(s: str) -> str:
    s = unicodedata.normalize("NFD", s.lower().replace("ı", "i"))
    return "".join(c for c in s if unicodedata.category(c) != "Mn")


_GLOSS = [(fold(stem), en) for stems, en in GLOSSARY.items() for stem in stems.split()]


def expand_query(question: str) -> str:
    f = fold(question)
    words = re.findall(r"\w[\w-]*", f)
    hits = [en for stem, en in _GLOSS if (len(stem) >= 2 and not stem.isascii() and stem in f) or any(w.startswith(stem) for w in words if stem.isascii())]
    return question + " " + " ".join(dict.fromkeys(hits))


class Index:
    def __init__(self, meta: dict, chunks: list[dict]):
        self.meta, self.chunks = meta, chunks
        self.tf = [Counter(tokens(c["section"] + " " + c["text"])) for c in chunks]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(chunks)
        self.idf = {w: math.log(1 + (n - c + 0.5) / (c + 0.5)) for w, c in df.items()}

    def search(self, query: str, k: int) -> list[dict]:
        q = Counter(tokens(query))
        scored = []
        for i, tf in enumerate(self.tf):
            s = sum(self.idf[w] * tf[w] * 2.4 / (tf[w] + 1.4 * (0.25 + 0.75 * self.len[i] / self.avg)) for w in q if w in tf)
            if s > 0:
                scored.append((s, i))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [{**self.chunks[i], "score": round(s, 2)} for s, i in scored[:k]]


_INDEXES: "OrderedDict[str, Index]" = OrderedDict()
_LOCK = threading.Lock()
MAX_IN_MEMORY = 6


def index_filing(doc: dict) -> Index:
    """Stores a report, replacing the previous one, so re-indexing can never create duplicates."""
    chunks = chunk_report(doc["content"], doc["form_type"])
    meta = {k: doc[k] for k in ("ticker", "company_name", "form_type", "filing_date", "accession_no", "source_url")}
    db = store()
    db.run("DELETE FROM filings WHERE ticker = ?", (doc["ticker"],))
    db.run("INSERT INTO filings (ticker, form, filing_date, accession, company, url, chunks) VALUES (?, ?, ?, ?, ?, ?, ?)",
           (doc["ticker"], doc["form_type"], doc["filing_date"], doc["accession_no"], doc["company_name"], doc["source_url"], json.dumps(chunks, ensure_ascii=False)))
    return _remember(Index(meta, chunks))


def _remember(ix: Index) -> Index:
    with _LOCK:
        _INDEXES[ix.meta["ticker"]] = ix
        _INDEXES.move_to_end(ix.meta["ticker"])
        while len(_INDEXES) > MAX_IN_MEMORY:
            _INDEXES.popitem(last=False)
    return ix


def load_index(ticker: str) -> Index | None:
    t = ticker.strip().upper().replace(".", "-")
    with _LOCK:
        if t in _INDEXES:
            _INDEXES.move_to_end(t)
            return _INDEXES[t]
    rows, _ = store().run("SELECT form, filing_date, accession, company, url, chunks FROM filings WHERE ticker = ?", (t,))
    if not rows:
        return None
    form, date, acc, name, url, chunks = rows[0]
    return _remember(Index({"ticker": t, "company_name": name, "form_type": form, "filing_date": date, "accession_no": acc, "source_url": url}, json.loads(chunks)))


def index_filing_to_chroma(json_file_path: str) -> Index:  # name used by app.py
    with open(json_file_path, encoding="utf-8") as f:
        return index_filing(json.load(f))
