"""
One-off diagnostic checks following up on graph_stats.py's summary.json:

  1. Is ppi_raw.csv real HuRI data or the 1-row fallback template? (decides
     whether protein-interacts-protein=0 edges is a real low-overlap finding
     or a download failure that needs re-running)
  2. Does the raw affinity column (Y) have a dominant sentinel/censor value
     (e.g. a huge round number meaning "no binding detected") that would
     distort the binds label if treated as a real quantitative measurement?
  3. Backup data/raw/ to Google Drive, so a fresh Colab session doesn't fall
     back to fetch failures the way raw_data analysis did earlier.
  4. Print a concrete pos_weight for Thanh vien B's loss function, computed
     from the real label balance (not the earlier fallback run's numbers).

Run standalone (same pattern as dataset.py / graph_stats.py):
    python -m src.data.diagnostics

Cheap to run: DTIDataPipeline's extractor is lazy, so this does NOT load
ChemBERTa/ESM-2/SapBERT - it only reads cached CSVs already on disk.
"""

import logging
import shutil
from pathlib import Path

import pandas as pd

from src.data.dataset import DatasetConfig, DTIDataPipeline, BiologicalStandardizer

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] - %(message)s")
logger = logging.getLogger("Diagnostics")

DRIVE_BACKUP_DIR = Path("/content/drive/MyDrive/DTI_Project_Artifacts")

# A single exact value repeating this often in a continuous measurement is
# already suspicious on its own - a real Kd/affinity reading essentially
# never lands on the exact same float thousands of times. NOTE: an earlier
# version of this check also required the value to sit far above the
# median, assuming a sentinel must be an extreme outlier - that assumption
# was wrong (a sentinel can cluster right at/near the median, which is
# exactly what happened here: Y=10000 repeating in 42% of rows, close to
# the 9800 median). Share alone is a more robust signal.
SENTINEL_MIN_SHARE = 0.03
# A value is flagged as "suspiciously round" if, after stripping trailing
# zeros, 2 or fewer significant digits remain (10000 -> "1", 1200 -> "12").
# Real continuous measurements rarely land on round numbers this often.
ROUND_NUMBER_MAX_SIG_DIGITS = 2


def _significant_digit_count(x: float) -> int:
    if x <= 0:
        return 99
    s = str(int(round(x))).rstrip("0")
    return max(len(s), 1)


def _diagnose_fasta_rejection(raw_val, min_len: int, max_len: int) -> str:
    """Pinpoints exactly which sanitize_fasta() check a value fails, instead
    of just showing a truncated preview and guessing."""
    if not raw_val or not isinstance(raw_val, str):
        return f"không phải string hợp lệ (type={type(raw_val).__name__})"
    cleaned = "".join(raw_val.split()).upper().rstrip("*")
    if not (min_len <= len(cleaned) <= max_len):
        return f"độ dài sau khi strip whitespace = {len(cleaned)}, ngoài khoảng [{min_len}, {max_len}]"
    invalid_chars = sorted(set(cleaned) - BiologicalStandardizer.STANDARD_AMINO_ACIDS)
    if invalid_chars:
        # show where the first invalid char sits so it's easy to spot in the raw string
        first_pos = next(i for i, c in enumerate(cleaned) if c in invalid_chars)
        return (
            f"chứa {len(invalid_chars)} loại ký tự ngoài 20 amino acid chuẩn: {invalid_chars} "
            f"(ký tự lạ đầu tiên ở vị trí {first_pos}: ...{cleaned[max(0, first_pos - 10):first_pos + 10]}...)"
        )
    return "hợp lệ theo mọi điều kiện - KHÔNG rõ vì sao bị loại, có thể là lỗi khác trong sanitize_fasta()."


def check_ppi_source(config: DatasetConfig, pipeline: DTIDataPipeline, df_raw: pd.DataFrame) -> None:
    print("=" * 60)
    print("1) PPI (HuRI): data thật hay fallback template?")
    print("=" * 60)
    ppi_path = config.raw_dir / "ppi_raw.csv"
    if not ppi_path.exists():
        print(f"Không tìm thấy {ppi_path} - chưa chạy `python -m src.data.dataset` lần nào.")
        return

    ppi_df = pd.read_csv(ppi_path)
    print(f"{len(ppi_df)} dòng, cột: {list(ppi_df.columns)}")
    if len(ppi_df) <= 5:
        print(">>> NGHI NGỜ FALLBACK (chỉ vài dòng = đúng kích thước template cứng trong code).")
        print("    Xóa cache rồi chạy lại để thử tải HuRI thật:")
        print(f"      import os; os.remove('{ppi_path}')")
        print("      !python -m src.data.dataset")
        print()
        return

    print(f">>> Data thật ({len(ppi_df)} dòng). Không dừng ở đây - kiểm thêm xem exact-match")
    print("    thất bại 100% là do overlap sinh học thấp thật, hay do khác kiểu biểu diễn sequence:")

    protein1_col = "Protein1" if "Protein1" in ppi_df.columns else None
    protein2_col = "Protein2" if "Protein2" in ppi_df.columns else None
    if not (protein1_col and protein2_col):
        print("    Không tìm thấy cột Protein1/Protein2 - bỏ qua kiểm tra độ dài.")
        print()
        return

    df_clean = pipeline.standardize(df_raw.copy())
    binding_fastas = set(df_clean["fasta"].dropna())
    binding_lengths = df_clean["fasta"].dropna().str.len()

    ppi_seqs = pd.concat([ppi_df[protein1_col], ppi_df[protein2_col]]).dropna().unique()
    ppi_clean = [
        BiologicalStandardizer.sanitize_fasta(s, config.min_fasta_length, config.max_fasta_length)
        for s in ppi_seqs
    ]
    ppi_clean = [s for s in ppi_clean if s]
    ppi_lengths = pd.Series([len(s) for s in ppi_clean])

    bindingdb_median = binding_lengths.median()

    if not ppi_clean:
        print(
            f"    Độ dài FASTA trung bình/median trong BindingDB (clean): "
            f"{binding_lengths.mean():.0f} / {bindingdb_median:.0f}"
        )
        print(
            f"    >>> 0/{len(ppi_seqs)} giá trị unique trong cột Protein1/Protein2 của HuRI "
            "pass được sanitize_fasta() - TOÀN BỘ bị loại, không phải một phần nhỏ."
        )
        print(
            "    Đây KHÔNG phải tín hiệu \"overlap thấp\" - sanitize_fasta() loại 1 chuỗi nếu: "
            "không phải string, ngoài khoảng [10, 1024] ký tự, hoặc chứa ký tự ngoài 20 amino acid "
            "chuẩn (vd: 'X', 'U', 'B', 'Z', 'O' - residue không xác định/hiếm). 0/N bị loại hết nghĩa "
            "là rất có thể cột Protein1/Protein2 KHÔNG chứa chuỗi amino acid thuần như giả định."
        )
        print("    Chẩn đoán cụ thể lý do bị loại cho 3 giá trị đầu tiên trong cột Protein1:")
        for raw_val in ppi_df[protein1_col].dropna().head(3).tolist():
            preview = str(raw_val)
            reason = _diagnose_fasta_rejection(raw_val, config.min_fasta_length, config.max_fasta_length)
            print(f"      - len={len(preview)}: {reason}")
        print()
        return

    exact_overlap = len(binding_fastas & set(ppi_clean))
    huri_median = ppi_lengths.median()

    print(f"    Độ dài FASTA trung bình/median trong BindingDB (clean): {binding_lengths.mean():.0f} / {bindingdb_median:.0f}")
    print(f"    Độ dài sequence trung bình/median trong HuRI (clean, unique): {ppi_lengths.mean():.0f} / {huri_median:.0f}")
    print(f"    Overlap ở MỨC NODE (protein có mặt ở đâu đó trong HuRI, chưa cần tạo cạnh): "
          f"{exact_overlap} / {len(binding_fastas)} protein BindingDB")

    # Node-level overlap (above) is necessary but not sufficient for an edge -
    # an edge also needs the OTHER endpoint of that HuRI pair to itself be in
    # our 946-protein set. Count that separately so "node overlap is decent
    # but edge count is tiny" (sparse connectivity among the overlapping
    # subset) can be told apart from "node overlap itself is near-zero"
    # (HuRI just doesn't cover this class of protein at all).
    protein1_clean = pd.Series([
        BiologicalStandardizer.sanitize_fasta(s, config.min_fasta_length, config.max_fasta_length)
        for s in ppi_df[protein1_col]
    ])
    protein2_clean = pd.Series([
        BiologicalStandardizer.sanitize_fasta(s, config.min_fasta_length, config.max_fasta_length)
        for s in ppi_df[protein2_col]
    ])
    both_sides_match = (protein1_clean.isin(binding_fastas)) & (protein2_clean.isin(binding_fastas))
    print(f"    Overlap ở MỨC EDGE (cả 2 đầu cặp PPI đều nằm trong BindingDB): {int(both_sides_match.sum())} / {len(ppi_df)} dòng HuRI")

    if exact_overlap > 10 and both_sides_match.sum() <= 5:
        print(
            "    >>> Overlap mức node khá (nhiều protein BindingDB CÓ xuất hiện trong HuRI), nhưng "
            "mức edge lại cực nhỏ - tức các protein đó tồn tại trong HuRI nhưng HIẾM KHI tương tác "
            "VỚI NHAU (chúng tương tác chủ yếu với các protein khác ngoài tập 946 của BindingDB). "
            "Đây là overlap thấp thật ở mức kết nối, không phải lỗi match."
        )
    elif exact_overlap <= 10:
        print(
            "    >>> Overlap mức node đã rất thấp ngay từ đầu - khớp với giả thuyết HuRI (xây bằng "
            "Yeast two-hybrid) có độ phủ kém với protein màng/receptor (GPCR, kinase...) vốn chiếm "
            "phần lớn tập target của BindingDB_Kd. Đây là giới hạn dữ liệu thật, nên ghi vào report."
        )

    print()


def check_affinity_sentinel(df_raw: pd.DataFrame) -> None:
    print("=" * 60)
    print("2) Affinity (Y): có sentinel/censor value không?")
    print("=" * 60)
    if "Y" not in df_raw.columns:
        print("Không có cột 'Y' trong raw data - bỏ qua.")
        return

    vc = df_raw["Y"].value_counts()
    print("Top 10 giá trị lặp nhiều nhất:")
    print(vc.head(10).to_string())

    top_val, top_count = vc.index[0], int(vc.iloc[0])
    top_share = top_count / len(df_raw)
    median_y = df_raw["Y"].median()
    print(
        f"\nGiá trị lặp nhiều nhất: Y={top_val}, xuất hiện {top_count} lần "
        f"({100 * top_share:.2f}% tổng số dòng); median toàn bộ cột = {median_y}"
    )

    round_count = sum(1 for v in vc.head(10).index if _significant_digit_count(v) <= ROUND_NUMBER_MAX_SIG_DIGITS)
    print(f"Trong top 10 giá trị lặp nhiều nhất, có {round_count}/10 giá trị là số tròn (ít chữ số có nghĩa).")

    if top_share > SENTINEL_MIN_SHARE:
        print(
            f">>> NGHI NGỜ: 1 giá trị duy nhất chiếm {100 * top_share:.1f}% toàn bộ dataset - "
            "không có phép đo affinity liên tục thật nào lặp lại y hệt nhiều đến vậy. "
            f"Kèm theo {round_count}/10 giá trị top là số tròn kiểu bậc 10 - khớp với kiểu "
            "BindingDB báo giá trị \"off-scale\"/censored (vd: \">10000 nM\") và dấu bất đẳng thức "
            "bị cắt mất khi xử lý qua PyTDC, chỉ còn lại con số biên."
        )
        print(
            "    Tác động thực tế: với affinity_threshold_nm hiện tại (30), các dòng sentinel vẫn "
            "đúng label=0 (vì 30 << các giá trị sentinel), nên NHÃN NHỊ PHÂN không bị sai. Nhưng "
            "cột Y liên tục không đáng tin để dùng làm regression target hay để tinh chỉnh lại "
            "ngưỡng sau này - nên ghi rõ vào report như một giới hạn/đặc điểm đã biết của dữ liệu."
        )
    else:
        print(">>> Không thấy dấu hiệu sentinel rõ ràng ở giá trị lặp nhiều nhất.")
    print()


def backup_raw_to_drive(config: DatasetConfig) -> None:
    print("=" * 60)
    print("3) Backup data/raw/ lên Google Drive")
    print("=" * 60)
    if not DRIVE_BACKUP_DIR.parent.exists():
        print(
            f"Drive chưa mount (không thấy {DRIVE_BACKUP_DIR.parent}) - chạy cell "
            "mount Drive (cell đầu notebook) trước rồi chạy lại script này."
        )
        return

    DRIVE_BACKUP_DIR.mkdir(parents=True, exist_ok=True)
    dest = DRIVE_BACKUP_DIR / "raw"
    shutil.copytree(config.raw_dir, dest, dirs_exist_ok=True)
    print(f"Đã backup {config.raw_dir} -> {dest}")
    print(
        "Từ giờ graph_stats.py chạy ở session Colab mới sẽ đọc được cache thật "
        "thay vì rơi vào fallback như lần trước."
    )
    print()


def print_pos_weight(pipeline: DTIDataPipeline, df_raw: pd.DataFrame) -> None:
    print("=" * 60)
    print("4) pos_weight cho Thành viên B (weighted BCE / Focal Loss)")
    print("=" * 60)
    df_clean = pipeline.standardize(df_raw)
    if "label" not in df_clean.columns:
        print("Không có cột 'label' sau standardize() - bỏ qua.")
        return

    n_pos = int((df_clean["label"] == 1).sum())
    n_neg = int((df_clean["label"] == 0).sum())
    pos_weight = n_neg / max(n_pos, 1)
    pos_frac = n_pos / max(n_pos + n_neg, 1)
    print(f"label=0 (neg): {n_neg} | label=1 (pos): {n_pos} | tỷ lệ pos: {100 * pos_frac:.1f}%")
    print(f"pos_weight đề xuất cho torch.nn.BCEWithLogitsLoss(pos_weight=...): {pos_weight:.2f}")
    print(f"(nếu dùng Focal Loss, alpha tham khảo quanh {1 - pos_frac:.2f} thay vì default 0.25)")
    print()


def run_diagnostics() -> None:
    config = DatasetConfig()
    # Cheap: extractor is lazy, so this does NOT load ChemBERTa/ESM-2/SapBERT.
    pipeline = DTIDataPipeline(config)

    raw_csv = config.raw_dir / "dti_raw.csv"
    if not raw_csv.exists():
        logger.warning(
            "No cached raw data at %s - run `python -m src.data.dataset` first.", raw_csv
        )
        return
    df_raw = pipeline.fetch_or_load_raw()

    check_ppi_source(config, pipeline, df_raw)
    check_affinity_sentinel(df_raw)
    backup_raw_to_drive(config)
    print_pos_weight(pipeline, df_raw)


if __name__ == "__main__":
    run_diagnostics()
