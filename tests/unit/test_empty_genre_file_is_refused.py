"""An empty genre file is refused at load, not read as a genre that declares no sections."""
import pytest

from kgspin_core.flow.native_genre import MalformedGenre, load_native_genre


@pytest.mark.parametrize("content", ["", "\n", "# only a comment\n"])
def test_an_empty_genre_file_is_refused(tmp_path, content):
    p = tmp_path / "empty.GENRE-v6.3.yaml"
    p.write_text(content, encoding="utf-8")
    with pytest.raises(MalformedGenre, match="empty"):
        load_native_genre(p)


def test_a_genre_with_identity_still_loads(tmp_path):
    p = tmp_path / "g.GENRE-v6.3.yaml"
    p.write_text("identity:\n  name: lorem\n  version: '1'\n", encoding="utf-8")
    assert load_native_genre(p).name == "lorem"
