import os
import pandas as pd
import xml.etree.ElementTree as ET
import streamlit as st
from databricks.sdk.runtime import dbutils

SUPPORTED_EXTENSIONS = [".csv", ".xlsx", ".parquet", ".json", ".xml"]

def read_all_files_from_dbfs(folder_path):
    """
    Reads all supported files from a DBFS folder into a dictionary of pandas DataFrames.
    Returns:
        dfs: dict[name_no_ext] = DataFrame
        xml_root_tags: dict[name_no_ext] = root_tag (for XML files)
    """
    files = dbutils.fs.ls(folder_path)
    dfs = {}
    xml_root_tags = {}

    for file_info in files:
        file_path = file_info.path
        base_name = os.path.basename(file_path)
        name_no_ext, ext = os.path.splitext(base_name)
        ext = ext.lower()

        if ext not in SUPPORTED_EXTENSIONS:
            print(f"Skipping unsupported file format: {base_name}")
            continue

        local_tmp_path = f"/tmp/{base_name}"
        dbutils.fs.cp(file_path, f"file:{local_tmp_path}")

        try:
            if ext == ".csv":
                df = pd.read_csv(local_tmp_path)
            elif ext == ".xlsx":
                df = pd.read_excel(local_tmp_path)
            elif ext == ".parquet":
                df = pd.read_parquet(local_tmp_path)
            elif ext == ".json":
                df = pd.read_json(local_tmp_path)
            elif ext == ".xml":
                df, root_tag = read_xml(local_tmp_path)
                xml_root_tags[name_no_ext.lower()] = root_tag
            else:
                continue  

            dfs[name_no_ext.lower()] = df
        except Exception as e:
            print(f"Error reading {base_name}: {e}")

    return dfs, xml_root_tags

def read_xml(file_path):
    """
    Reads an XML file into a DataFrame and returns the correct row tag
    (the repeated child element under the root).
    """
    import xml.etree.ElementTree as ET
    import pandas as pd

    tree = ET.parse(file_path)
    root = tree.getroot()
    root_tag = root.tag

    child_tags = [child.tag for child in root]
    if child_tags:
        from collections import Counter
        row_tag = Counter(child_tags).most_common(1)[0][0]
    else:
        row_tag = root_tag

    try:
        df = pd.read_xml(file_path, xpath=f".//{row_tag}")
    except Exception:
        rows = []

        def recursive_parse(element, parent_path=""):
            row = {}
            for child in element:
                path = f"{parent_path}/{child.tag}" if parent_path else child.tag
                if len(child):
                    row.update(recursive_parse(child, parent_path=path))
                else:
                    row[path] = child.text
            return row

        for elem in root.findall(f".//{row_tag}"):
            rows.append(recursive_parse(elem))
        df = pd.DataFrame(rows)

    return df, row_tag


def get_dataframes_head(df_dict, n=5):
    return {name: df.head(n) for name, df in df_dict.items()}

def get_dataframes_dtypes(df_dict):
    return {name: df.dtypes.astype(str).to_dict() for name, df in df_dict.items()}

# --- Streamlit code for loading files ---
active_dbfs_path = st.session_state.get("user_dbfs_path") or st.session_state.get("dbfs_path")

if active_dbfs_path:
    with st.spinner("Reading uploaded files into DataFrames..."):
        dfs, xml_root_tags = read_all_files_from_dbfs(active_dbfs_path)
        
        st.session_state["dfs"] = dfs
        st.session_state["df_heads"] = get_dataframes_head(dfs, n=5)
        st.session_state["df_dtypes"] = get_dataframes_dtypes(dfs)
        st.session_state["xml_root_tags"] = xml_root_tags

    st.success(f"{len(dfs)} file(s) loaded into memory.")

    # Display previews
    for name, df_head in st.session_state["df_heads"].items():
        st.markdown(f"### `{name}` — Preview")
        tag_row = {col: classify_column(col) for col in df_head.columns}
        preview_df = pd.concat([pd.DataFrame([tag_row]), df_head], ignore_index=True)

        def highlight_first_row(row):
            return ['background-color: #ffffff; color: #000000; font-weight: bold;']*len(row) if row.name == 0 else ['']*len(row)

        st.dataframe(preview_df.style.apply(highlight_first_row, axis=1))



# def to_agent_state(state_dict):
#         """
#         Accepts a base state dict and returns an extended version with dfs and metadata
#         """
#         return {
#             **state_dict,
#             "dfs": self.dfs,
#             "df_heads": self.df_heads,
#             "df_dtypes": self.df_dtypes,
#         }
