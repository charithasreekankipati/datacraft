# db_utils.py

import databricks.sql as sql
import streamlit as st

def get_databricks_connection(token):
    return sql.connect(
        server_hostname="dbc-83de24b5-b7ed.cloud.databricks.com",
        http_path="/sql/1.0/warehouses/0069c79611dc9f7e",
        access_token=token
    )

def execute_statements(statements, token):
    try:
        connection = get_databricks_connection(token)
        cursor = connection.cursor()

        for stmt in statements:
            cursor.execute(stmt)

        cursor.close()
        connection.close()
        return True, None
    except Exception as e:
        return False, e

def create_catalog(catalog_name, token):
    statements = [
        f"CREATE CATALOG IF NOT EXISTS {catalog_name}",
        f"GRANT ALL PRIVILEGES ON CATALOG {catalog_name} TO `account users`"
    ]
    success, error = execute_statements(statements, token)
    if success:
        st.success(f"Catalog '{catalog_name}' created and privileges granted to 'account users'.")
    else:
        st.error(f"Error creating catalog or granting permissions: {error}")

def create_schema(catalog_name, schema_name, token):
    statements = [
        f"CREATE SCHEMA IF NOT EXISTS {catalog_name}.{schema_name}",
        f"GRANT ALL PRIVILEGES ON SCHEMA {catalog_name}.{schema_name} TO `account users`"
    ]
    success, error = execute_statements(statements, token)
    if success:
        st.success(f"Schema '{schema_name}' created and privileges granted to 'account users'.")
    else:
        st.error(f"Error creating schema or granting permissions: {error}")

def create_volume_in_schema(catalog_name, schema_name, volume_name, token):
    statements = [
        f"CREATE VOLUME IF NOT EXISTS {catalog_name}.{schema_name}.{volume_name}",
        f"GRANT ALL PRIVILEGES ON VOLUME {catalog_name}.{schema_name}.{volume_name} TO `account users`"
    ]
    success, error = execute_statements(statements, token)
    if success:
        st.success(f"Volume '{volume_name}' created and privileges granted to 'account users'.")
    else:
        st.error(f"Error creating volume or granting permissions: {error}")
