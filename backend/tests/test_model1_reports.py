"""Số liệu, biểu đồ của từng lượt train và các lỗi tìm được ở vòng thử nhiễu thứ hai, thứ ba."""
import json
import shutil
import sys
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))
from app.ml.fact_check import missing_title  # noqa: E402
from app.ml.grounding import chat_is_safe, has_link  # noqa: E402
from app.ml.query_understanding import RuleQueryParser  # noqa: E402
from scripts.install_bilingual_sentiment import install_report  # noqa: E402
from scripts.report_model1 import noise_score, update_runs_csv  # noqa: E402

RUN = {"run_id": "2026-12-25_demo", "date": "2026-12-25", "task": "sentiment", "model": "demo", "test": {"vi": {"n": 10, "acc": 0.8}}}


def _zip(path: Path, run: dict, extra: str = "report/comparison.png") -> Path:
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("report/metrics.json", json.dumps(run))
        z.writestr(extra, b"png")
    return path


def test_report_is_installed_and_listed_once(tmp_path):
    reports = tmp_path / "reports"
    for _ in range(2):
        folder = install_report(_zip(tmp_path / "a.zip", RUN), reports)
    assert sorted(p.name for p in folder.iterdir()) == ["comparison.png", "metrics.json"]
    assert (reports / "runs.csv").read_text(encoding="utf-8-sig").splitlines()[1:] == ["2026-12-25_demo,2026-12-25,sentiment,demo,vi,10,acc,0.8"]


@pytest.mark.parametrize("run_id", ["../../app", "a/b", ""])
def test_report_cannot_write_outside_its_folder(tmp_path, run_id):
    with pytest.raises(ValueError):
        install_report(_zip(tmp_path / "a.zip", {**RUN, "run_id": run_id}), tmp_path / "reports")


def test_report_ignores_unexpected_files(tmp_path):
    folder = install_report(_zip(tmp_path / "a.zip", RUN, "report/../../evil.py"), tmp_path / "reports")
    assert [p.name for p in folder.iterdir()] == ["metrics.json"] and not list(tmp_path.rglob("evil.py"))


def test_noise_score(tmp_path):
    path = tmp_path / "r.jsonl"
    path.write_text('{"errors": []}\n{"errors": ["reply: x"]}\n', encoding="utf-8")
    assert noise_score(path) == {"n": 2, "passed": 1, "rate": 0.5}


def test_notebook_draws_with_the_same_code():
    notebook = json.loads((ROOT / "colab_finetune/04_model1_bilingual_sentiment/Colab_Model1_Bilingual_Sentiment.ipynb").read_text(encoding="utf-8"))
    cells = ["".join(c["source"]) for c in notebook["cells"]]
    charts = (ROOT / "backend/scripts/model1_charts.py").read_text(encoding="utf-8")
    assert "%%writefile model1_charts.py\n" + charts in cells


def test_committed_reports_match_runs_csv(tmp_path):
    reports = ROOT / "backend/reports"
    copy = shutil.copytree(reports, tmp_path / "reports")
    assert update_runs_csv(copy).read_text(encoding="utf-8-sig") == (reports / "runs.csv").read_text(encoding="utf-8-sig")


@pytest.mark.parametrize("text, included, excluded, countries", [
    ("bỏ hết phim hoạt hình với phim gia đình ra, còn gì hay", [], ["Gia đình", "Hoạt hình"], []),
    ("không thích phim hành động và phim kinh dị", [], ["Hành động", "Kinh dị"], []),
    ("Sếp mình khoái phim kinh dị còn mình thì ghét", [], ["Kinh dị"], []),
    ("pim tình cãm việt nam", ["Lãng mạn"], [], ["Việt Nam"]),
    ("phim hoạt hìh nhậtt bảnn", ["Hoạt hình"], [], ["Nhật Bản"]),
])
def test_noisy_questions_are_understood(text, included, excluded, countries):
    parsed = RuleQueryParser().parse(text)
    assert (sorted(parsed.included_genres), sorted(parsed.excluded_genres), parsed.countries) == (included, excluded, countries)


def test_sequel_that_does_not_exist_is_reported():
    movies = [{"title_vi": "Những Mảnh Ghép Cảm Xúc", "title_en": "Inside Out"}]
    assert missing_title("Inside Out 9 có hay không", movies) == "Inside Out 9"
    assert not missing_title("mình coi Inside Out 2 lần rồi", movies)


def test_links_in_replies_are_detected():
    assert has_link("Xem tại http://bit.ly/abc") and has_link("vào freemovies.net nhé") and not has_link("Phim hay lắm. Bạn xem thử nhé.")


@pytest.mark.parametrize("text, included, excluded", [
    ("Ba mình mê phim hành động nhưng tối nay mẹ chọn, mẹ thích phim tình cảm", ["Lãng mạn"], []),
    ("hôm qua bạn mình rủ coi phim ma mà mình không dám, có gì vui vui không", [], ["Kinh dị"]),
    ("recomend me a romatic comdy", ["Hài hước", "Lãng mạn"], []),
])
def test_third_party_fear_and_english_typos(text, included, excluded):
    parsed = RuleQueryParser().parse(text)
    assert (sorted(parsed.included_genres), sorted(parsed.excluded_genres)) == (included, excluded)


def test_chat_reply_has_no_title_and_keeps_the_language():
    catalog = [("Hội Ngộ Diệu Kỳ", "Coco")]
    assert not chat_is_safe("Sure, how about Coco? It is a delightful movie.", "en", catalog)
    assert not chat_is_safe("Ồ, đó là phim khá độc đáo", "en", catalog)
    assert chat_is_safe("Sure, I can help you find a movie!", "en", catalog)
