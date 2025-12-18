from databricks import sql
from databricks.sdk.core import Config
import os
import streamlit as st

cfg = Config()  # Uses env vars: DATABRICKS_HOST, DATABRICKS_TOKEN

# def get_connection(http_path):
#     return sql.connect(
#         server_hostname=cfg.host,
#         http_path=http_path,
#         access_token=cfg.token,
#     )
DATABRICKS_TOKEN = dbutils.secrets.get(
    scope="my-app-secrets",
    key="databricks_token"
)

def get_connection(http_path):
    return sql.connect(
                        server_hostname = "dbc-7bb63daf-94f7.cloud.databricks.com",
                        http_path = "/sql/1.0/warehouses/db1292020d4aa7ce",
                        access_token = DATABRICKS_TOKEN
                        )

def get_csv_files_from_dbfs_folder(folder_path):
    from databricks.sdk.runtime import dbutils
    files = dbutils.fs.ls(folder_path)
    return [f.path for f in files if f.name.endswith(".csv")]

def create_table_from_csv(file_path, table_name, conn):
    with conn.cursor() as cursor:
        ddl = f"""
        CREATE TABLE IF NOT EXISTS {table_name}
        as 
        SELECT * FROM read_files("{file_path}",
        format => "csv",
        header => true,
        sep => ','
        )
        """
        cursor.execute(ddl)
        print(f"Created table: {table_name}")

def create_all_tables_and_read(folder_path, catalog_schema, http_path):
    # st.write("tring to establish connection: ", http_path)
    conn = get_connection(http_path)
    # st.write("connection established: ", conn)
    csv_files = get_csv_files_from_dbfs_folder(folder_path)
    table_dfs = {}

    for file_path in csv_files:
        base = os.path.basename(file_path)
        name_no_ext = os.path.splitext(base)[0].lower()
        table_name = f"{catalog_schema}.{name_no_ext}"
        # st.write("trying to create table: ",file_path, table_name)
        create_table_from_csv(file_path, table_name, conn)
        # st.write("table created: ",file_path, table_name)
        # Read table into DataFrame
        with conn.cursor() as cursor:
            cursor.execute(f"SELECT * FROM {table_name}")
            df = cursor.fetchall_arrow().to_pandas()
            table_dfs[name_no_ext] = df

    return table_dfs
