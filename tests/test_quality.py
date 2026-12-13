import pandas as pd

from core.data.quality import check_frame, run_quality
from core.data.store import PriceStore
from tests.helpers import make_frame


def _store_with_index(tmp_path, n=30):
    store = PriceStore(tmp_path)
    store.write("^CRSLDX", make_frame("2024-01-01", n, base=1000, seed=9))
    return store


def test_clean_data_has_no_issues(tmp_path):
    store = _store_with_index(tmp_path)
    store.write("AAA", make_frame("2024-01-01", 30, seed=1))
    report = run_quality(store)
    assert report.ok, report.text()
    assert "No issues" in report.text()
    assert report.calendar_source == "^CRSLDX"


def test_detects_injected_bad_tick_jump(tmp_path):
    store = _store_with_index(tmp_path)
    frame = make_frame("2024-01-01", 30, seed=1)
    frame.iloc[15, frame.columns.get_loc("close")] *= 3.0   # +200% then back
    store.write("AAA", frame)
    report = run_quality(store, jump_threshold=0.40)
    kinds = report.counts()
    assert kinds.get("jump", 0) == 2           # up on the tick day, down the next
    assert any("AAA" == i.symbol for i in report.by_kind("jump"))


def test_split_style_jump_is_labelled_when_adj_close_is_smooth(tmp_path):
    store = _store_with_index(tmp_path)
    frame = make_frame("2024-01-01", 30, seed=1)
    frame.loc[frame.index[15]:, "close"] *= 0.5   # raw close halves, adj_close smooth
    store.write("AAA", frame)
    report = run_quality(store)
    jump = report.by_kind("jump")[0]
    assert "split/bonus" in jump.detail


def test_detects_zero_and_negative_prices(tmp_path):
    store = _store_with_index(tmp_path)
    frame = make_frame("2024-01-01", 30, seed=1)
    frame.iloc[5, frame.columns.get_loc("close")] = 0.0
    frame.iloc[6, frame.columns.get_loc("low")] = -1.0
    store.write("AAA", frame)
    report = run_quality(store)
    details = " ".join(i.detail for i in report.by_kind("non_positive"))
    assert "close" in details and "low" in details


def test_detects_gaps_against_index_calendar(tmp_path):
    store = _store_with_index(tmp_path)
    frame = make_frame("2024-01-01", 30, seed=1).drop(
        [pd.Timestamp("2024-01-10"), pd.Timestamp("2024-01-11")]
    )
    store.write("AAA", frame)
    gaps = run_quality(store).by_kind("gap")
    assert len(gaps) == 1
    assert gaps[0].dates == ["2024-01-10", "2024-01-11"]


def test_detects_stale_symbol(tmp_path):
    store = _store_with_index(tmp_path, n=40)
    store.write("OLD", make_frame("2024-01-01", 10, seed=1))
    report = run_quality(store, stale_days=7)
    stale = report.by_kind("stale")
    assert [i.symbol for i in stale] == ["OLD"]


def test_detects_duplicate_dates_in_raw_file(tmp_path):
    store = _store_with_index(tmp_path)
    store.write("AAA", make_frame("2024-01-01", 30, seed=1))
    # corrupt the stored file by hand: duplicate one row
    path = tmp_path / "prices" / "AAA.parquet"
    raw = pd.read_parquet(path)
    pd.concat([raw, raw.iloc[[3]]]).to_parquet(path, index=False)
    report = run_quality(store)
    assert len(report.by_kind("duplicate_dates")) == 1


def test_union_calendar_used_when_no_index(tmp_path):
    store = PriceStore(tmp_path)
    store.write("AAA", make_frame("2024-01-01", 30, seed=1))
    report = run_quality(store)
    assert report.calendar_source == "union of stored dates"


def test_empty_store_report(tmp_path):
    report = run_quality(PriceStore(tmp_path))
    assert report.ok and report.symbols_checked == 0


def test_check_frame_directly_and_text_summary():
    frame = make_frame(periods=10)
    frame.iloc[4, frame.columns.get_loc("close")] = -5.0
    issues = check_frame("AAA", frame)
    assert any(i.kind == "non_positive" for i in issues)


def test_report_text_lists_issue_kinds(tmp_path):
    store = _store_with_index(tmp_path)
    frame = make_frame("2024-01-01", 30, seed=1)
    frame.iloc[5, frame.columns.get_loc("close")] = 0.0
    store.write("AAA", frame)
    text = run_quality(store).text()
    assert "[non_positive]" in text and "AAA" in text
