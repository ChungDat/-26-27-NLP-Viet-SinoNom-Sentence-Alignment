#!/usr/bin/env python3
"""
Text Alignment Script

This script performs character-level alignment between HanNom and DichAm text using
Levenshtein distance with dictionary-based compatibility checking, and outputs
plain TSV and Excel files, a separate colorized Excel file, and JSON statistics.

Usage:
    python scripts/align_texts.py configs/alignment_configs/sample-config.yaml

Input CSV format:
    HanNom,DichAm
    漢字,hán tự
    ...

Optional input column:
    Bbox: coordinates stored as text, preserved unchanged in TSV and Excel output.
    Example: "[10, 20, 110, 60]" (x_min, y_min, x_max, y_max).

Output:
    - <input><suffix>.tsv and .xlsx: optional ID, Bbox and configured text columns present in input
    - <input><suffix>_color.xlsx: same columns, with alignment colors
    - statistic.json: aggregate and per-row alignment statistics
"""

import pandas as pd
import numpy as np
import argparse
import yaml
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def resolve_project_path(path_value) -> Path:
    """Resolve a configured path relative to the project root unless absolute."""
    path = Path(path_value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path
import ast
import re
import json
from xlsxwriter import Workbook


def load_config(config_path):
    """Load alignment configuration from YAML file"""
    with open(config_path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def load_translation_dict(dict_path, encoding="utf-8-sig"):
    """Load QuocNgu to SinoNom translation dictionary"""
    df = pd.read_csv(dict_path, encoding=encoding)

    # Group SinoNom characters by QuocNgu word
    trans_dict = {}
    for _, row in df.iterrows():
        quoc_ngu = str(row["QuocNgu"]).strip().lower()
        sino_nom = str(row["SinoNom"]).strip()

        if quoc_ngu not in trans_dict:
            trans_dict[quoc_ngu] = set()
        trans_dict[quoc_ngu].add(sino_nom)

    # Convert sets to lists for consistency
    return {k: list(v) for k, v in trans_dict.items()}


def load_similarity_dict(dict_path, encoding="utf-8-sig"):
    """Load SinoNom character similarity dictionary"""
    df = pd.read_csv(dict_path, encoding=encoding)
    
    # Create dictionary mapping characters to their similar characters
    similar_dict = {}
    for _, row in df.iterrows():
        input_char = str(row["Input Character"]).strip()
        similar_chars_str = str(row["Top 20 Similar Characters"]).strip()
        
        # Parse the string representation of the list
        try:
            similar_chars = ast.literal_eval(similar_chars_str)
            # Include the original character plus similar ones
            similar_dict[input_char] = [input_char] + similar_chars
        except (ValueError, SyntaxError):
            # If parsing fails, just use the original character
            similar_dict[input_char] = [input_char]
    
    return similar_dict


def is_compatible(sino_nom_char, quoc_ngu_word, trans_dict):
    """
    Check if a SinoNom character is compatible with a QuocNgu word
    based on dictionary lookup

    Args:
        sino_nom_char: Single SinoNom character from OCR result
        quoc_ngu_word: Vietnamese word from ground truth
        trans_dict: Dictionary mapping QuocNgu words to possible SinoNom characters
    """
    if not sino_nom_char or not quoc_ngu_word:
        return False

    quoc_ngu_lower = quoc_ngu_word.strip().lower()
    possible_sino_chars = trans_dict.get(quoc_ngu_lower, [])

    return sino_nom_char in possible_sino_chars


def is_similarity_compatible(sino_nom_char, quoc_ngu_word, trans_dict, similar_dict):
    """
    Check if a SinoNom character is compatible with a QuocNgu word through character similarity
    
    Args:
        sino_nom_char: Single SinoNom character from OCR result
        quoc_ngu_word: Vietnamese word from ground truth
        trans_dict: Dictionary mapping QuocNgu words to possible SinoNom characters
        similar_dict: Dictionary mapping characters to their similar characters list
    
    Returns:
        tuple: (is_compatible, replacement_char) - replacement_char is the similar char that matches
    """
    if not sino_nom_char or not quoc_ngu_word:
        return False, None
        
    quoc_ngu_lower = quoc_ngu_word.strip().lower()
    expected_sino_chars = trans_dict.get(quoc_ngu_lower, [])
    
    if not expected_sino_chars:
        return False, None
    
    # Get similar characters for the OCR result
    similar_chars = similar_dict.get(sino_nom_char, [sino_nom_char])
    
    # Find intersection between expected characters and similar characters
    matches = list(set(expected_sino_chars) & set(similar_chars))
    
    if matches:
        # Return the first match as replacement character
        return True, matches[0]
    
    return False, None


def tokenize_sinonom(text, damaged_tokens=None):
    """Keep configured damage markers intact; split remaining text into characters."""
    if damaged_tokens is None:
        damaged_tokens = []
    if not isinstance(damaged_tokens, list) or any(
        not isinstance(token, str) or not token or token != token.strip()
        for token in damaged_tokens
    ):
        raise ValueError("alignment.damaged_tokens must be a list of non-empty strings without surrounding whitespace")
    if not damaged_tokens:
        return list(text.strip())
    # Prefer longer markers when one marker is a prefix of another.
    markers = sorted(set(damaged_tokens), key=lambda token: (-len(token), token))
    pattern = "|".join(re.escape(token) for token in markers)
    return re.findall(pattern + r"|[\s\S]", text.strip())


def levenshtein_align(
    sino_nom_text, quoc_ngu_text, trans_dict, costs=None, sino_nom_ocr_text=None, similar_dict=None,
    damaged_tokens=None
):
    """
    Perform alignment between SinoNom characters and QuocNgu words using Levenshtein distance
    with dictionary-based compatibility checking, optional OCR fallback, and similarity checking

    Args:
        sino_nom_text: SinoNom text string (characters without spaces)
        quoc_ngu_text: QuocNgu text string (space-separated words)
        trans_dict: Translation dictionary mapping QuocNgu words to SinoNom characters
        costs: Dictionary with alignment costs (match, mismatch, insertion, deletion)
        sino_nom_ocr_text: Optional fallback OCR text for mismatched characters
        similar_dict: Optional similarity dictionary for character matching
        damaged_tokens: Optional list of damage markers treated as single characters

    Returns:
        tuple: (aligned_sino_nom, aligned_quoc_ngu, alignment_info)
    """
    if costs is None:
        costs = {"match": 0, "mismatch": 1, "insertion": 1, "deletion": 1}

    # SinoNom: individual characters
    sino_nom_chars = tokenize_sinonom(sino_nom_text, damaged_tokens)

    # Optional OCR fallback characters
    sino_nom_ocr_chars = None
    if sino_nom_ocr_text:
        sino_nom_ocr_chars = tokenize_sinonom(sino_nom_ocr_text, damaged_tokens)

    # QuocNgu: split by spaces to get words
    quoc_ngu_words = quoc_ngu_text.strip().split()

    m, n = len(sino_nom_chars), len(quoc_ngu_words)

    # Initialize DP matrix
    dp = np.zeros((m + 1, n + 1), dtype=int)
    backtrace = np.full((m + 1, n + 1), "", dtype=object)

    # Initialize boundaries
    for i in range(m + 1):
        dp[i][0] = i
        if i > 0:
            backtrace[i][0] = "U"  # Up (deletion of sino nom char)

    for j in range(n + 1):
        dp[0][j] = j
        if j > 0:
            backtrace[0][j] = "L"  # Left (insertion of quoc ngu word)

    # Fill DP matrix
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            sino_nom_char = sino_nom_chars[i - 1]
            quoc_ngu_word = quoc_ngu_words[j - 1]

            # Check compatibility: can this QuocNgu word translate to this SinoNom character?
            match = is_compatible(sino_nom_char, quoc_ngu_word, trans_dict)
            subst_cost = costs["match"] if match else costs["mismatch"]

            # Calculate costs for three operations
            options = [
                (dp[i - 1][j] + costs["deletion"], "U"),  # Deletion
                (dp[i][j - 1] + costs["insertion"], "L"),  # Insertion
                (dp[i - 1][j - 1] + subst_cost, "D"),  # Match/Substitution
            ]

            dp[i][j], backtrace[i][j] = min(options)

    # Backtrack to get alignment
    aligned_sino_nom = []
    aligned_quoc_ngu = []
    alignment_info = []  # Store match type: True=match, False=mismatch, "ocr_fallback"=OCR fallback match, "similarity"=similarity match

    i, j = m, n
    while i > 0 or j > 0:
        if i > 0 and j > 0 and backtrace[i][j] == "D":
            # Diagonal: align both SinoNom character and QuocNgu word
            sino_nom_char = sino_nom_chars[i - 1]
            quoc_ngu_word = quoc_ngu_words[j - 1]

            # Check primary compatibility
            is_match = is_compatible(sino_nom_char, quoc_ngu_word, trans_dict)

            if is_match:
                # Primary match
                aligned_sino_nom.append(sino_nom_char)
                aligned_quoc_ngu.append(quoc_ngu_word)
                alignment_info.append(True)
            elif sino_nom_ocr_chars and i - 1 < len(sino_nom_ocr_chars):
                # Check OCR fallback if primary fails
                ocr_char = sino_nom_ocr_chars[i - 1]
                is_ocr_match = is_compatible(ocr_char, quoc_ngu_word, trans_dict)

                if is_ocr_match:
                    # OCR fallback match - use OCR character
                    aligned_sino_nom.append(ocr_char)
                    aligned_quoc_ngu.append(quoc_ngu_word)
                    alignment_info.append("ocr_fallback")
                elif similar_dict:
                    # Check similarity fallback if OCR also fails
                    is_similar, replacement_char = is_similarity_compatible(sino_nom_char, quoc_ngu_word, trans_dict, similar_dict)
                    
                    if is_similar:
                        # Similarity match - use similar character
                        aligned_sino_nom.append(replacement_char)
                        aligned_quoc_ngu.append(quoc_ngu_word)
                        alignment_info.append("similarity")
                    else:
                        # All methods failed
                        aligned_sino_nom.append(sino_nom_char)
                        aligned_quoc_ngu.append(quoc_ngu_word)
                        alignment_info.append(False)
                else:
                    # No similarity dictionary available, use primary (mismatch)
                    aligned_sino_nom.append(sino_nom_char)
                    aligned_quoc_ngu.append(quoc_ngu_word)
                    alignment_info.append(False)
            elif similar_dict:
                # No OCR fallback, check similarity directly
                is_similar, replacement_char = is_similarity_compatible(sino_nom_char, quoc_ngu_word, trans_dict, similar_dict)
                
                if is_similar:
                    # Similarity match - use similar character
                    aligned_sino_nom.append(replacement_char)
                    aligned_quoc_ngu.append(quoc_ngu_word)
                    alignment_info.append("similarity")
                else:
                    # No match found
                    aligned_sino_nom.append(sino_nom_char)
                    aligned_quoc_ngu.append(quoc_ngu_word)
                    alignment_info.append(False)
            else:
                # No fallbacks available, use primary (mismatch)
                aligned_sino_nom.append(sino_nom_char)
                aligned_quoc_ngu.append(quoc_ngu_word)
                alignment_info.append(False)

            i -= 1
            j -= 1
        elif i > 0 and backtrace[i][j] == "U":
            # Up: SinoNom character with no QuocNgu match (deletion)
            aligned_sino_nom.append(sino_nom_chars[i - 1])
            aligned_quoc_ngu.append("_")
            alignment_info.append(False)  # Mismatch (deletion)
            i -= 1
        elif j > 0 and backtrace[i][j] == "L":
            # Left: QuocNgu word with no SinoNom match (insertion)
            aligned_sino_nom.append("_")
            aligned_quoc_ngu.append(quoc_ngu_words[j - 1])
            alignment_info.append(False)  # Mismatch (insertion)
            j -= 1

    # Reverse because we built the alignment backwards
    aligned_sino_nom.reverse()
    aligned_quoc_ngu.reverse()
    alignment_info.reverse()

    return aligned_sino_nom, aligned_quoc_ngu, alignment_info


def build_output_dataframe(alignments, config):
    """Keep only requested columns present in the original CSV, in output order."""
    dataset = config["dataset"]
    columns = dataset.get("columns", {})
    source = resolve_project_path(dataset["input_file"])
    id_column = columns.get("id_column", "ID")
    original = pd.read_csv(
        source, encoding=columns.get("encoding", "utf-8-sig"),
        dtype={id_column: str} if id_column else None,
    )
    nom = columns.get("sinonom_column", "HanNom")
    qn = columns.get("quocngu_column", "DichAm")
    ocr = columns.get("fallback_column", "Fallback")
    selected = list(dict.fromkeys(c for c in [id_column, nom, qn, ocr, "Bbox"] if c and c in original.columns))
    result = original[selected].copy()
    for item in alignments:
        idx = item["row_index"]
        result.at[idx, nom] = "".join(item["aligned_sinonom"])
        result.at[idx, qn] = " ".join(item["aligned_quoc_ngu"])
    return result


def create_alignment_tsv(alignments, output_path, config):
    build_output_dataframe(alignments, config).to_csv(
        output_path, sep="\t", index=False, encoding="utf-8-sig"
    )
    print(f"Alignment TSV saved to: {output_path}")



def create_plain_excel(alignments, output_path, config):
    frame = build_output_dataframe(alignments, config)
    with Workbook(str(output_path), {"strings_to_formulas": False, "strings_to_urls": False}) as workbook:
        sheet = workbook.add_worksheet("Alignment Results")
        for col, name in enumerate(frame.columns):
            sheet.write(0, col, name)
            sheet.set_column(col, col, 50 if name == "Bbox" else 60)
        for idx, row in frame.iterrows():
            for col, name in enumerate(frame.columns):
                value = row[name]
                sheet.write(idx + 1, col, "" if pd.isna(value) else value)
    print(f"Plain Excel saved to: {output_path}")


def create_colorized_excel(alignments, output_path, config):
    frame = build_output_dataframe(alignments, config)
    columns = config["dataset"].get("columns", {})
    nom = columns.get("sinonom_column", "HanNom")
    qn = columns.get("quocngu_column", "DichAm")
    lookup = {item["row_index"]: item for item in alignments}
    mapping = config.get("output", {}).get("color_mapping", {})
    with Workbook(str(output_path), {"strings_to_formulas": False, "strings_to_urls": False}) as workbook:
        sheet = workbook.add_worksheet("Alignment Results")
        header = workbook.add_format({"bold": True})
        formats = {
            kind: workbook.add_format({"font_color": mapping.get(kind, {}).get("hex", color)})
            for kind, color in {"match": "000000", "mismatch": "FF0000",
                                "ocr_fallback": "008000", "similarity": "0000FF"}.items()
        }
        for col, name in enumerate(frame.columns):
            sheet.write(0, col, name, header)
            sheet.set_column(col, col, 50 if name == "Bbox" else 60)
        for idx, row in frame.iterrows():
            item = lookup.get(idx)
            for col, name in enumerate(frame.columns):
                if item is not None and name in (nom, qn):
                    elements = item["aligned_sinonom"] if name == nom else item["aligned_quoc_ngu"]
                    fragments = []
                    for pos, (element, info) in enumerate(zip(elements, item["alignment_info"])):
                        kind = "match" if info is True else ("mismatch" if info is False else info)
                        text = element + (" " if name == qn and pos < len(elements) - 1 else "")
                        fragments.extend([formats[kind], text])
                    if len(fragments) == 2:
                        sheet.write_string(idx + 1, col, fragments[1], fragments[0])
                    elif fragments:
                        sheet.write_rich_string(idx + 1, col, *fragments)
                else:
                    value = row[name]
                    sheet.write(idx + 1, col, "" if pd.isna(value) else value)
    print(f"Colorized Excel saved to: {output_path}")


def create_statistics(alignments, output_path, config, input_rows, considered_rows):
    """Rates use alignment positions, including gaps; fallback matches count as matches."""
    frame = build_output_dataframe([], config)
    id_column = config["dataset"].get("columns", {}).get("id_column", "ID")
    lookup = {item["row_index"]: item for item in alignments}
    rows = []
    for idx, row in frame.iterrows():
        item = lookup.get(idx)
        entry = {"row_index": int(idx), "status": "processed" if item else (
            "skipped_empty" if idx < considered_rows else "not_processed")}
        if id_column and id_column in frame.columns:
            entry[id_column] = None if pd.isna(row[id_column]) else str(row[id_column])
        if "Bbox" in frame.columns:
            entry["Bbox"] = None if pd.isna(row["Bbox"]) else str(row["Bbox"])
        if item:
            info = item["alignment_info"]
            errors = sum(value is False for value in info)
            total = len(info)
            entry.update({
                "alignment_positions": total,
                "primary_match_count": sum(value is True for value in info),
                "fallback_count": info.count("ocr_fallback"),
                "similarity_count": info.count("similarity"),
                "hannom_error_count": item["hannom_error_count"],
                "fallback_error_count": item["fallback_error_count"],
                "match_count": total - errors,
                "match_rate": (total - errors) / total if total else 0,
                "mismatch_rate": errors / total if total else 0,
            })
        rows.append(entry)
    processed = [entry for entry in rows if entry["status"] == "processed"]
    totals = {key: sum(entry[key] for entry in processed) for key in (
        "alignment_positions", "primary_match_count", "fallback_count",
        "similarity_count", "hannom_error_count", "match_count")}
    total = totals["alignment_positions"]
    totals["match_rate"] = totals["match_count"] / total if total else 0
    totals["mismatch_rate"] = totals["hannom_error_count"] / total if total else 0
    ocr_errors = [entry["fallback_error_count"] for entry in processed if entry["fallback_error_count"] is not None]
    totals["fallback_error_count"] = sum(ocr_errors) if ocr_errors else None
    totals.update({"input_rows": input_rows, "considered_rows": considered_rows,
                   "processed_rows": len(processed),
                   "skipped_empty_rows": considered_rows - len(processed),
                   "not_processed_rows": input_rows - considered_rows})
    statistics = {
        "definitions": {
            "match_rate": "(primary + Fallback + similarity matches) / alignment positions, including gaps",
            "mismatch_rate": "Unresolved mismatches and gaps / alignment positions; 0 when no positions are processed",
            "hannom_error_count": "Unresolved HanNom mismatches and gaps after Fallback and similarity correction",
            "fallback_error_count": "Mismatches and gaps in separate Fallback alignment with similarity enabled",
        },
        "summary": totals, "rows": rows,
    }
    Path(output_path).write_text(json.dumps(statistics, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Statistics saved to: {output_path}")


def resolve_output_paths(config):
    """Resolve output directory relative to the project root, and validate file names."""
    output = config["output"]
    input_path = resolve_project_path(config["dataset"]["input_file"])
    directory = resolve_project_path(output.get("directory", str(input_path.parent)))
    filename = output.get("filename", input_path.stem + output.get("suffix", "_align") + ".tsv")
    statistics_filename = output.get("statistics_filename", "statistic.json")
    for key, value in (("filename", filename), ("statistics_filename", statistics_filename)):
        if not isinstance(value, str) or not value.strip() or Path(value).name != value or value in (".", ".."):
            raise ValueError(f"output.{key} must be a file name without directories")
    filename = Path(filename)
    if not filename.suffix:
        filename = filename.with_suffix(".tsv")
    elif filename.suffix.lower() != ".tsv":
        raise ValueError("output.filename must have a .tsv extension or no extension")
    if Path(statistics_filename).suffix.lower() != ".json":
        raise ValueError("output.statistics_filename must have a .json extension")
    plain = directory / filename
    color = directory / (filename.stem + "_color.xlsx")
    return plain, plain.with_suffix(".xlsx"), color, directory / statistics_filename


def process_alignment(config):
    """Main processing function using configuration"""

    # Get configuration sections
    dataset_config = config["dataset"]
    dict_config = config["dictionary"]
    alignment_config = config["alignment"]
    output_config = config["output"]
    processing_config = config.get("processing", {})

    # Resolve paths
    input_csv = resolve_project_path(dataset_config["input_file"])
    dict_path = resolve_project_path(dict_config["translation_dict"])
    tsv_output_path, excel_output_path, color_output_path, statistics_path = resolve_output_paths(config)

    # Load input data with configured encoding
    columns_config = dataset_config.get("columns", {})
    csv_encoding = columns_config.get("encoding", "utf-8-sig")

    if processing_config.get("verbose", True):
        print(f"Loading input CSV: {input_csv}")

    df = pd.read_csv(input_csv, encoding=csv_encoding)

    # Get column names from config
    sinonom_column = columns_config.get("sinonom_column", "HanNom")
    quocngu_column = columns_config.get("quocngu_column", "DichAm")
    fallback_column = columns_config.get(
        "fallback_column", "Fallback"
    )

    # Validate required columns exist
    if sinonom_column not in df.columns:
        raise ValueError(
            f"HanNom column '{sinonom_column}' not found in CSV. Available columns: {list(df.columns)}"
        )
    if quocngu_column not in df.columns:
        raise ValueError(
            f"DichAm column '{quocngu_column}' not found in CSV. Available columns: {list(df.columns)}"
        )

    # Check if optional OCR column exists
    use_ocr_fallback = (
        fallback_column and fallback_column in df.columns
    )

    if processing_config.get("verbose", True):
        columns_info = f"HanNom='{sinonom_column}', DichAm='{quocngu_column}'"
        if use_ocr_fallback:
            columns_info += (
                f", Fallback='{fallback_column}' (fallback enabled)"
            )
        else:
            columns_info += " (no OCR fallback)"
        print(f"Using columns: {columns_info}")

    # Load translation dictionary
    if processing_config.get("verbose", True):
        print(f"Loading translation dictionary: {dict_path}")

    dict_encoding = dict_config.get("encoding", "utf-8-sig")
    trans_dict = load_translation_dict(dict_path, dict_encoding)

    if processing_config.get("verbose", True):
        print(f"Loaded {len(trans_dict)} QuocNgu entries")

    # Load similarity dictionary if configured
    similar_dict = None
    if "similarity_dict" in dict_config:
        similarity_path = resolve_project_path(dict_config["similarity_dict"])
        if similarity_path.exists():
            if processing_config.get("verbose", True):
                print(f"Loading similarity dictionary: {similarity_path}")
            similar_dict = load_similarity_dict(similarity_path, dict_encoding)
            if processing_config.get("verbose", True):
                print(f"Loaded {len(similar_dict)} character similarity entries")
        else:
            if processing_config.get("verbose", True):
                print(f"Warning: Similarity dictionary not found: {similarity_path}")
    else:
        if processing_config.get("verbose", True):
            print("No similarity dictionary configured")

    # Process each line
    alignments = []
    total_matches = 0
    total_chars = 0

    # Get alignment costs from config
    costs = alignment_config.get(
        "costs", {"match": 0, "mismatch": 1, "insertion": 1, "deletion": 1}
    )

    batch_size = processing_config.get("batch_size", 100)
    damaged_tokens = alignment_config.get("damaged_tokens", [])
    # Validate configuration even if the input has no usable rows.
    tokenize_sinonom("", damaged_tokens)
    show_progress = processing_config.get("show_progress", True)

    input_rows = len(df)

    # Apply quick test limit if enabled
    if config.get("quick_test", False):
        test_limit = config.get("test_limit", 10)
        df = df.head(test_limit)
        if processing_config.get("verbose", True):
            print(f"Quick test mode enabled: processing only first {test_limit} rows")

    if processing_config.get("verbose", True):
        print(f"Processing {len(df)} text pairs...")
        print(f"Using costs: {costs}")

    for idx, row in df.iterrows():
        sinonom_text = str(row[sinonom_column]).strip()
        quoc_ngu_text = str(row[quocngu_column]).strip()

        # Get optional OCR fallback text
        sinonom_ocr_text = None
        if use_ocr_fallback:
            sinonom_ocr_text = str(row[fallback_column]).strip()
            if sinonom_ocr_text == "nan":
                sinonom_ocr_text = None

        if (
            not sinonom_text
            or not quoc_ngu_text
            or sinonom_text == "nan"
            or quoc_ngu_text == "nan"
        ):
            if processing_config.get("verbose", True):
                print(f"Warning: Empty text in line {idx + 1}, skipping")
            continue

        # Perform alignment with configured costs and optional OCR fallback and similarity checking
        aligned_sinonom, aligned_quoc_ngu, alignment_info = levenshtein_align(
            sinonom_text, quoc_ngu_text, trans_dict, costs, sinonom_ocr_text, similar_dict,
            damaged_tokens=damaged_tokens
        )

        # Compute error count for HanNom (count only strict mismatches)
        hannom_error_count = sum(1 for info in alignment_info if info == False)

        # If Fallback column exists for this row, run a separate alignment to count errors
        fallback_error_count = None
        if use_ocr_fallback and sinonom_ocr_text:
            _, _, ocr_alignment_info = levenshtein_align(
                sinonom_ocr_text, quoc_ngu_text, trans_dict, costs, None, similar_dict,
                damaged_tokens=damaged_tokens
            )
            fallback_error_count = sum(1 for info in ocr_alignment_info if info == False)

        # Track rows by their original CSV index; preserve Bbox in exports
        alignment_data = {
            "sinonom_text": sinonom_text,
            "quoc_ngu_text": quoc_ngu_text,
            "aligned_sinonom": aligned_sinonom,
            "aligned_quoc_ngu": aligned_quoc_ngu,
            "alignment_info": alignment_info,
            "row_index": idx,
            "hannom_error_count": hannom_error_count,
            "fallback_error_count": fallback_error_count,
        }
        alignments.append(alignment_data)

        # Update statistics (count True, "ocr_fallback", and "similarity" as matches)
        line_matches = sum(
            1 for info in alignment_info if info == True or info == "ocr_fallback" or info == "similarity"
        )
        line_total = len(alignment_info)
        total_matches += line_matches
        total_chars += line_total

        if show_progress and processing_config.get("verbose", True):
            ocr_fallbacks = sum(1 for info in alignment_info if info == "ocr_fallback")
            similarity_matches = sum(1 for info in alignment_info if info == "similarity")
            primary_matches = sum(1 for info in alignment_info if info == True)
            match_str = (
                f"{line_matches}/{line_total} matches ({line_matches / line_total:.1%})"
            )
            if ocr_fallbacks > 0 or similarity_matches > 0:
                details = []
                if primary_matches > 0:
                    details.append(f"Primary: {primary_matches}")
                if ocr_fallbacks > 0:
                    details.append(f"Fallback: {ocr_fallbacks}")
                if similarity_matches > 0:
                    details.append(f"Similar: {similarity_matches}")
                match_str += f" [{', '.join(details)}]"
            print(f"Line {idx + 1}: {match_str}")

    # Export plain text, a separate colorized workbook, and statistics.
    tsv_output_path.parent.mkdir(parents=True, exist_ok=True)
    create_alignment_tsv(alignments, tsv_output_path, config)
    create_plain_excel(alignments, excel_output_path, config)
    create_colorized_excel(alignments, color_output_path, config)
    create_statistics(alignments, statistics_path, config, input_rows, len(df))

    # Print final statistics
    overall_accuracy = total_matches / total_chars if total_chars > 0 else 0
    print(f"\nAlignment Results:")
    print(f"Total characters processed: {total_chars}")
    print(f"Total matches: {total_matches}")
    print(f"Match rate: {overall_accuracy:.2%}")
    print(f"Mismatch rate: {(total_chars - total_matches) / total_chars if total_chars else 0:.2%}")


def main():
    parser = argparse.ArgumentParser(
        description="Align HanNom and DichAm text using Levenshtein distance with dictionary lookup"
    )
    parser.add_argument("config_path", help="Path to alignment configuration YAML file")

    args = parser.parse_args()

    # Load configuration
    config_path = Path(args.config_path)
    if not config_path.exists():
        print(f"Error: Config file not found: {config_path}")
        return 1

    try:
        config = load_config(config_path)
        print(f"Loaded configuration: {config['dataset']['name']}")

        # Validate required paths exist
        input_path = resolve_project_path(config["dataset"]["input_file"])
        dict_path = resolve_project_path(config["dictionary"]["translation_dict"])

        if not input_path.exists():
            print(f"Error: Input file not found: {input_path}")
            return 1
                                    
        if not dict_path.exists():
            print(f"Error: Dictionary file not found: {dict_path}")
            return 1

        output_paths = resolve_output_paths(config)

        print(f"Input: {input_path}")
        for output_path in output_paths:
            print(f"Output: {output_path}")

        # Process alignment
        process_alignment(config)
        print(f"Alignment completed successfully!")
        return 0

    except Exception as e:
        print(f"Error during processing: {e}")
        return 1


if __name__ == "__main__":
    exit(main())
