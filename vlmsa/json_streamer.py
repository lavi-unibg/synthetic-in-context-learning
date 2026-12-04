import json
import os
from pathlib import Path
import decimal
from typing import Any, Dict, Iterator
from vlmsa.log import logger

try:  # optional: streaming reader for large JSON arrays
    import ijson
except ImportError:
    ijson = None

class DecimalEncoder(json.JSONEncoder):
    """JSON encoder that writes ``Decimal`` values (returned by ijson) as floats."""
    def default(self, o):
        if isinstance(o, decimal.Decimal):
            return float(o)
        return super().default(o)

class JSONStreamWriter:
    """Writes items one at a time to a JSON array or a JSON Lines (``.jsonl``) file.

    ``mode="w"`` starts a new file, ``mode="a"`` appends to an existing one (for a JSON array the
    closing bracket is removed and written again on ``close``).
    """

    def __init__(self, file_path: Path | str, mode: str = "w", is_jsonl: bool | None = None):
        self.file_path = Path(file_path)
        self.file_path.parent.mkdir(parents=True, exist_ok=True)
        self.mode = mode
        self.count = 0
        self.is_first = True

        if is_jsonl is None:
            self.is_jsonl = self.file_path.suffix.lower() == ".jsonl"
        else:
            self.is_jsonl = is_jsonl

        if self.is_jsonl:
            open_mode = "a" if (mode == "a" and self.file_path.exists()) else "w"
            self.file = open(self.file_path, open_mode, encoding="utf-8")
        else:
            if mode == "a" and self.file_path.exists() and self.file_path.stat().st_size > 0:
                self.file = open(self.file_path, "r+", encoding="utf-8")
                content = self.file.read()
                
                close_bracket_pos = content.rfind("]")
                if close_bracket_pos != -1:
                    before_bracket = content[:close_bracket_pos].strip()
                    self.is_first = before_bracket.endswith("[")
                    self.file.seek(close_bracket_pos)
                    self.file.truncate()
                else:
                    # File not properly closed: keep appending at the end.
                    self.file.seek(0, os.SEEK_END)
                    self.is_first = False
            else:
                self.file = open(self.file_path, "w", encoding="utf-8")
                self.file.write("[\n")
                self.is_first = True

    def write_item(self, item: dict) -> None:
        """Appends one item and flushes it to disk."""
        if self.is_jsonl:
            line = json.dumps(item,cls=DecimalEncoder, ensure_ascii=False)
            self.file.write(line + "\n")
        else:
            if not self.is_first:
                self.file.write(",\n")
            else:
                self.is_first = False

            dumped = json.dumps(item, cls=DecimalEncoder, ensure_ascii=False, indent=2)
            indented = "\n".join("  " + line for line in dumped.splitlines())
            self.file.write(indented)
        
        self.file.flush()
        self.count += 1

    def close(self) -> None:
        """Closes the JSON array (if any) and the file."""
        if self.file and not self.file.closed:
            if not self.is_jsonl:
                self.file.write("\n]\n")
            self.file.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.close()

    @staticmethod
    def iter_json_items(file_path: Path | str, is_jsonl: bool | None = None) -> Iterator[Dict[str, Any]]:
        """Yields the items of a JSON array or JSON Lines file without loading it all in memory."""
        file_path = Path(file_path)
        if not file_path.exists():
            err_msg = f"File not found at path: {file_path.resolve()}"
            logger.error(err_msg)
            raise FileNotFoundError(err_msg)

        if is_jsonl is None:
            is_jsonl = file_path.suffix.lower() == ".jsonl"

        if is_jsonl:
            with open(file_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        yield json.loads(line)
        else:
            with open(file_path, "rb") as f:
                if ijson is not None:
                    for item in ijson.items(f, "item"):
                        yield item
                else:
                    logger.warning(
                        "Library 'ijson' is not installed. Falling back to json.load(). "
                        "For optimal memory efficiency on large datasets, install ijson via `pip install ijson`."
                    )
                    f.seek(0)
                    data = json.load(f)
                    for item in data:
                        yield item