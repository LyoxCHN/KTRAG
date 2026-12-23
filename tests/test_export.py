import pytest
from ktrag.export import export
from ktrag.io_utils import write_json
def test_export_refuses_partial(tmp_path):
    p=tmp_path/"metrics.json"
    write_json(p,{"status":"synthetic_or_partial"})
    with pytest.raises(ValueError,match="not export"):
        export(p,tmp_path/"paper.tex")
    assert not (tmp_path/"paper.tex").exists()
