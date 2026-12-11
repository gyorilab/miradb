import json
from collections import defaultdict
from pathlib import Path

EXTRACTION_METHODS_PATH = Path(__file__).parent / "extraction_methods.json"

with EXTRACTION_METHODS_PATH.open("r") as f:
    json_data = json.load(f)
    EXTRACTION_METHODS_INFO = json_data["extraction_methods"]
    EXTRACTION_METHODS_PRIORITY = json_data["extraction_method_priority"]
    EXTRACTION_METHOD_LABELS = {
        m["extraction_method"]: m["label"] for m in EXTRACTION_METHODS_INFO
    }


def collect_method_folders(model_path: Path) -> tuple[dict[str, set[str]], set[str]]:
    """Map each method folder name to the PMIDs that have it.

    Parameters
    ----------
    model_path :
        Root directory containing one folder per PMID.

    Returns
    -------
    :
        A dictionary from method folder name to the set of PMIDs that have
        that folder under ``tm``, and the set of PMIDs with no ``tm`` folder.
    """
    papers_by_method = defaultdict(set)
    papers_without_tm = set()
    for paper_dir in model_path.iterdir():
        if not paper_dir.is_dir():
            continue
        tm_dir = paper_dir / "tm"
        if not tm_dir.is_dir():
            papers_without_tm.add(paper_dir.name)
            continue
        for method_dir in tm_dir.iterdir():
            if method_dir.is_dir():
                papers_by_method[method_dir.name].add(paper_dir.name)
    return papers_by_method, papers_without_tm
