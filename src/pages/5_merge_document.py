from __future__ import annotations

from pathlib import Path

import streamlit as st

try:
    from ..merge_pdf import (
        DEFAULT_SUBFOLDERS,
        ImageCandidate,
        collect_unique_images,
        discover_missing_subfolders,
        find_non_increasing_indices,
        merge_images_to_pdf,
    )
except ImportError:
    from merge_pdf import (  # type: ignore[no-redef]
        DEFAULT_SUBFOLDERS,
        ImageCandidate,
        collect_unique_images,
        discover_missing_subfolders,
        find_non_increasing_indices,
        merge_images_to_pdf,
    )


def _discover_document_dirs(base_dir: Path = Path(".")) -> list[str]:
    """Return workspace subdirectories that contain at least one image subfolder."""
    found: list[str] = []
    for entry in sorted(base_dir.iterdir(), key=lambda p: p.name.lower()):
        if not entry.is_dir() or entry.name.startswith("."):
            continue
        if any((entry / sub).is_dir() for sub in DEFAULT_SUBFOLDERS) or discover_missing_subfolders(entry):
            found.append(entry.name)
    return found


def _sync_order_state(
    state_key: str,
    candidates: list[ImageCandidate],
    reset: bool = False,
) -> None:
    """Initialize or refresh the ordered filename list and exclusion set in session state."""
    filenames = [c.filename for c in candidates]
    if reset or state_key not in st.session_state:
        st.session_state[state_key] = {
            "order": list(filenames),
            "excluded": set(),
            "last_sig": tuple(filenames),
        }
        return

    state = st.session_state[state_key]
    if state.get("last_sig") != tuple(filenames):
        existing_order = [f for f in state.get("order", []) if f in set(filenames)]
        new_files = [f for f in filenames if f not in set(existing_order)]
        state["order"] = existing_order + new_files
        state["excluded"] = {
            f for f in state.get("excluded", set()) if f in set(filenames)
        }
        state["last_sig"] = tuple(filenames)


def main() -> None:
    st.header("5. Merge Unique Images to PDF")
    st.caption(
        "Combine images from a document folder into a single `<document_name>_updated.pdf`, "
        "keeping each filename once and verifying strictly increasing page indices."
    )

    # --- Document selection ---
    available_docs = _discover_document_dirs()
    col_doc_input, col_doc_pick = st.columns([2, 1])

    with col_doc_pick:
        if available_docs:
            picked = st.selectbox(
                "Detected documents",
                options=["(custom)"] + available_docs,
                index=0,
            )
            if picked != "(custom)":
                st.session_state["document_name"] = picked

    with col_doc_input:
        doc_name = st.text_input(
            "Document folder (`<document_name>`)",
            key="document_name",
            placeholder="e.g. T1_Sách Truyện Các Thánh (Tháng 1)",
        ).strip()

    if not doc_name:
        st.info("Enter or select a `<document_name>` folder to begin.")
        return

    doc_dir = Path(doc_name)
    if not doc_dir.is_dir():
        st.error(f"Directory not found: `{doc_dir}`")
        return

    # --- Subfolder selection & priority ---
    st.subheader("1. Subfolders & Conflict Priority")
    col_folders, col_priority = st.columns([1, 1])

    selected_folders: list[str] = []
    candidate_folders = list(DEFAULT_SUBFOLDERS) + discover_missing_subfolders(doc_dir)
    with col_folders:
        st.write("Include subfolders:")
        for folder in candidate_folders:
            exists = (doc_dir / folder).is_dir()
            label = f"`{folder}/`" + ("" if exists else " (not found)")
            if st.checkbox(
                label,
                value=exists,
                disabled=not exists,
                key=f"merge_inc_{folder}",
            ):
                selected_folders.append(folder)

    if not selected_folders:
        folders_list = ", ".join(f"`{f}`" for f in DEFAULT_SUBFOLDERS)
        st.warning(f"Select at least one existing subfolder ({folders_list}).")
        return

    with col_priority:
        priority_options = [
            f for f in selected_folders
        ]
        primary_folder = st.selectbox(
            "Highest-priority folder on filename collision",
            options=priority_options,
            index=0,
            key="merge_primary_folder",
        )
        folders_priority = [primary_folder] + [
            f for f in selected_folders if f != primary_folder
        ]

    # --- Collision overrides ---
    _, raw_collisions = collect_unique_images(doc_dir, folders_priority=folders_priority)
    folder_overrides: dict[str, str] = {}

    if raw_collisions:
        with st.expander(
            f"⚠️ {len(raw_collisions)} filename collision(s) across subfolders — choose which copy to keep",
            expanded=True,
        ):
            for fname, occurrences in sorted(raw_collisions.items()):
                folder_choices = [occ.folder for occ in occurrences]
                chosen = st.selectbox(
                    f"`{fname}`",
                    options=folder_choices,
                    index=0,
                    key=f"merge_override_{doc_name}_{fname}",
                )
                folder_overrides[fname] = chosen

    candidates, _ = collect_unique_images(
        doc_dir,
        folders_priority=folders_priority,
        folder_overrides=folder_overrides,
    )

    if not candidates:
        st.warning("No image files found in the selected subfolders.")
        return

    candidate_by_name = {c.filename: c for c in candidates}
    state_key = f"merge_state::{doc_dir.resolve()}"
    _sync_order_state(state_key, candidates)
    state = st.session_state[state_key]

    # --- Ordering & Swap UI ---
    st.subheader("2. Verify Order & Fix Swapped Images")

    ctrl_col1, ctrl_col2, ctrl_col3 = st.columns([1, 1, 2])
    with ctrl_col1:
        if st.button("Reset to index-sorted order", use_container_width=True):
            _sync_order_state(state_key, candidates, reset=True)
            st.rerun()
    with ctrl_col2:
        show_thumbs = st.checkbox("Show thumbnails", value=False, key="merge_show_thumbs")
    with ctrl_col3:
        st.caption(
            f"Unique filenames: **{len(candidates)}** | "
            f"Included: **{len(candidates) - len(state['excluded'])}**"
        )

    ordered_names: list[str] = state["order"]
    included_candidates = [
        candidate_by_name[name]
        for name in ordered_names
        if name not in state["excluded"]
    ]

    # Quick swap tool for large documents
    with st.expander("Quick swap two positions", expanded=False):
        max_pos = len(ordered_names)
        sc1, sc2, sc3 = st.columns([1, 1, 1])
        with sc1:
            pos_a = st.number_input(
                "Position A (1-based)", min_value=1, max_value=max_pos, value=1, step=1
            )
        with sc2:
            pos_b = st.number_input(
                "Position B (1-based)",
                min_value=1,
                max_value=max_pos,
                value=min(2, max_pos),
                step=1,
            )
        with sc3:
            st.write("")
            st.write("")
            if st.button("Swap A ↔ B", use_container_width=True):
                ia, ib = int(pos_a) - 1, int(pos_b) - 1
                if ia != ib:
                    ordered_names[ia], ordered_names[ib] = (
                        ordered_names[ib],
                        ordered_names[ia],
                    )
                    st.rerun()

    # Validation banner
    issues = find_non_increasing_indices(included_candidates)
    if not included_candidates:
        st.warning("No images are currently included for merging.")
    elif issues:
        st.warning(
            f"Found {len(issues)} index order issue(s) in the included sequence:\n"
            + "\n".join(f"- Position {pos + 1}: {msg}" for pos, msg in issues[:10])
            + ("\n- ..." if len(issues) > 10 else "")
        )
    else:
        st.success(
            f"All {len(included_candidates)} included image(s) have unique filenames "
            "and strictly increasing indices."
        )

    # Interactive list
    for idx, fname in enumerate(ordered_names):
        cand = candidate_by_name[fname]
        is_included = fname not in state["excluded"]

        cols = st.columns([0.5, 0.7, 3.2, 1.0, 1.0, 0.5, 0.5])
        with cols[0]:
            st.write(f"**#{idx + 1}**")
        with cols[1]:
            checked = st.checkbox(
                "Use",
                value=is_included,
                key=f"merge_use_{doc_name}_{fname}",
                label_visibility="collapsed",
            )
            if checked and fname in state["excluded"]:
                state["excluded"].remove(fname)
                st.rerun()
            elif not checked and fname not in state["excluded"]:
                state["excluded"].add(fname)
                st.rerun()
        with cols[2]:
            st.text(cand.filename)
            if show_thumbs:
                st.image(str(cand.path), width=180)
        with cols[3]:
            st.caption(f"`{cand.folder}/`")
        with cols[4]:
            st.caption(f"idx: `{cand.index_label}`")
        with cols[5]:
            if st.button("↑", key=f"merge_up_{doc_name}_{idx}", disabled=idx == 0):
                ordered_names[idx - 1], ordered_names[idx] = (
                    ordered_names[idx],
                    ordered_names[idx - 1],
                )
                st.rerun()
        with cols[6]:
            if st.button(
                "↓",
                key=f"merge_down_{doc_name}_{idx}",
                disabled=idx == len(ordered_names) - 1,
            ):
                ordered_names[idx + 1], ordered_names[idx] = (
                    ordered_names[idx],
                    ordered_names[idx + 1],
                )
                st.rerun()

    # --- Export PDF ---
    st.subheader("3. Export Merged PDF")
    default_pdf_path = doc_dir / f"{doc_dir.name}_updated.pdf"
    output_path_str = st.text_input(
        "Output PDF path",
        value=str(default_pdf_path),
        key=f"merge_out_path_{doc_name}",
    ).strip()

    if st.button(
        "Merge & Save PDF",
        type="primary",
        disabled=not included_candidates or not output_path_str,
    ):
        try:
            pdf_bytes = merge_images_to_pdf(
                [c.path for c in included_candidates],
                output_path=output_path_str,
            )
            st.session_state["merge_last_pdf"] = (
                Path(output_path_str).name,
                pdf_bytes,
                output_path_str,
                len(included_candidates),
            )
        except Exception as exc:
            st.error(f"Failed to merge PDF: {exc}")

    if "merge_last_pdf" in st.session_state:
        dl_name, dl_bytes, saved_path, page_count = st.session_state["merge_last_pdf"]
        st.success(f"Saved {page_count} page(s) to `{saved_path}`.")
        st.download_button(
            label=f"Download {dl_name}",
            data=dl_bytes,
            file_name=dl_name,
            mime="application/pdf",
        )


if __name__ == "__main__":
    main()
