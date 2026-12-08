import json
import sys
from pathlib import Path

import numpy as np
import pytest

from src import build_embeddings as be

MOVIES = [
    {
        "movie_id": 2000001, "tmdb_id": 1000001, "title": "Người Sắt (2008)", "english_title": "Iron Man",
        "original_language": "en", "tmdb_genres": ["Action", "Science Fiction"], "genres": ["Action", "Sci-Fi"],
        "overview": "Tỷ phú  Tony Stark\nchế tạo bộ giáp.",
    },
    {
        "movie_id": 2000002, "tmdb_id": 1000002, "title": "Bò Sữa Bay (2026)", "english_title": "Bò Sữa Bay",
        "original_language": "vi", "tmdb_genres": ["Drama"], "overview": "",
    },
    {"movie_id": 2000003, "tmdb_id": 1000003, "title": "Godzilla Trừ Không (2026)", "english_title": "",
     "original_language": "xx", "tmdb_genres": [], "genres": "Horror|Sci-Fi"},
    {"tmdb_id": 1000004, "title": "Untitled"},
]


def _fake_encoder(dim=8):
    def encode(texts):
        rng = np.random.default_rng(len(texts))
        return rng.normal(size=(len(texts), dim)) * 3.0        # deliberately not unit length
    return encode


def _write_catalog(tmp_path: Path, movies=MOVIES) -> Path:
    (tmp_path / "vn_movies.json").write_text(json.dumps({"meta": {}, "movies": movies}, ensure_ascii=False), "utf-8")
    return tmp_path


def test_movie_text_template_and_missing_fields():
    full = be.movie_text(MOVIES[0])
    assert full == (
        "passage: Người Sắt (Iron Man). Thể loại: Action, Science Fiction. "
        "Quốc gia/Ngôn ngữ: Anh/Mỹ, tiếng Anh. Nội dung: Tỷ phú Tony Stark chế tạo bộ giáp."
    )
    same_title = be.movie_text(MOVIES[1])
    assert same_title == "passage: Bò Sữa Bay. Thể loại: Drama. Quốc gia/Ngôn ngữ: Việt Nam, tiếng Việt"
    sparse = be.movie_text(MOVIES[2], prefix="")
    assert sparse == "Godzilla Trừ Không. Thể loại: Horror, Sci-Fi. Quốc gia/Ngôn ngữ: xx"
    assert be.movie_text({"title": "Untitled"}) == "passage: Untitled"
    for text in (full, same_title, sparse):
        assert "()" not in text and ": ." not in text and ".." not in text and "Nội dung: " not in sparse


def test_prefix_depends_on_model():
    assert be.default_prefix("intfloat/multilingual-e5-small") == "passage: "
    assert be.default_prefix(be.FALLBACK_MODEL) == ""


def test_build_writes_unit_float32_rows_and_ordered_meta(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sentence_transformers", None)      # must not be needed
    out = be.build(_write_catalog(tmp_path), model_name="fake/e5-test", encoder=_fake_encoder(8))
    emb = np.load(tmp_path / be.EMBEDDINGS_FILE, allow_pickle=False)
    meta = json.loads((tmp_path / be.META_FILE).read_text("utf-8"))
    assert emb.shape == (len(MOVIES), 8) and emb.dtype == np.float32
    np.testing.assert_allclose(np.linalg.norm(emb, axis=1), 1.0, atol=1e-6)
    assert meta["movie_ids"] == [2000001, 2000002, 2000003, 2000004]     # row order of vn_movies.json
    assert meta["dim"] == 8 and meta["n_movies"] == 4 and meta["model"] == "fake/e5-test"
    assert meta["n_missing_overview"] == 3 and meta["text_prefix"] == "passage: "
    assert meta["text_samples"][0].startswith("passage: Người Sắt (Iron Man)")
    assert {"created_at", "text_template", "normalized"} <= set(meta)
    assert np.array_equal(out["embeddings"], emb)


def test_build_rejects_bad_encoder_output_and_duplicates(tmp_path):
    _write_catalog(tmp_path)
    with pytest.raises(ValueError):
        be.build(tmp_path, encoder=lambda texts: np.ones((len(texts) - 1, 4)))
    _write_catalog(tmp_path, MOVIES[:2] + [dict(MOVIES[0])])
    with pytest.raises(ValueError):
        be.build(tmp_path, encoder=_fake_encoder())


def test_runtime_code_does_not_import_sentence_transformers():
    api_src = Path(__file__).resolve().parents[1] / "api" / "main.py"
    assert "sentence_transformers" not in api_src.read_text(encoding="utf-8")
    build_src = Path(be.__file__).read_text(encoding="utf-8")
    top_level = build_src.split("def encode_texts")[0]
    assert "import sentence_transformers" not in top_level and "from sentence_transformers" not in top_level
