# Copyright 2014 Cloudera Inc.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import uuid
from unittest.mock import Mock

import pytest

from sqlalchemy.engine import create_engine
from sqlalchemy import (Table, Column, select, insert, text, cast, literal,
                        Date, DateTime, Time, inspect)
from sqlalchemy.schema import MetaData, CreateTable

from impala.sqlalchemy import STRING, INT, DOUBLE, TINYINT, DATE, VARCHAR
from impala.tests.util import ImpylaTestEnv
import pandas as pd

TEST_ENV = ImpylaTestEnv()


def create_partitioned_test_table():
    metadata = MetaData()
    # TODO: add other types to this table (e.g., functional.all_types)
    return Table("mytable",
                    metadata,
                    Column('col1', STRING),
                    Column('col2', TINYINT),
                    Column('col3', INT),
                    Column('col4', DOUBLE),
                    Column('col5', DATE),
                    Column('col6', VARCHAR(10)),
                    impala_partitioned_by='(part_col STRING)',
                    impala_stored_as='PARQUET',
                    impala_table_properties={
                      'transactional': 'true',
                      'transactional_properties': 'insert_only'
                    })

def create_simple_test_table():
  metadata = MetaData()
  return Table("mytable",
               metadata,
               Column('col1', STRING),
               Column('col2', TINYINT),
               Column('col3', INT),
               Column('col4', DOUBLE)
               )

def create_test_engine(diealect):
    host = "[%s]" % TEST_ENV.host if ":" in TEST_ENV.host else TEST_ENV.host
    return create_engine('{0}://{1}:{2}'.format(diealect, host, TEST_ENV.port))

def test_sqlalchemy_impala_compilation():
    engine = create_test_engine("impala")
    observed = CreateTable(create_partitioned_test_table()).compile(engine)
    # The default dialect assumes DATE support, so 'col5' stays DATE.
    expected = ('\nCREATE TABLE mytable (\n\tcol1 STRING, \n\tcol2 TINYINT, '
                '\n\tcol3 INT, \n\tcol4 DOUBLE, \n\tcol5 DATE, \n\tcol6 VARCHAR(10)\n)'
                '\nPARTITIONED BY (part_col STRING)\nSTORED AS PARQUET\n'
                "TBLPROPERTIES ('transactional' = 'true', "
                "'transactional_properties' = 'insert_only')\n\n")
    assert expected == str(observed)


def test_sqlalchemy_impala4_compilation():
    engine = create_test_engine("impala4")
    observed = CreateTable(create_partitioned_test_table()).compile(engine)
    # The DATE column type of 'col5' will be left as is.
    expected = ('\nCREATE TABLE mytable (\n\tcol1 STRING, \n\tcol2 TINYINT, '
                '\n\tcol3 INT, \n\tcol4 DOUBLE, \n\tcol5 DATE, \n\tcol6 VARCHAR(10)\n)'
                '\nPARTITIONED BY (part_col STRING)\nSTORED AS PARQUET\n'
                "TBLPROPERTIES ('transactional' = 'true', "
                "'transactional_properties' = 'insert_only')\n\n")
    assert expected == str(observed)


def test_sqlalchemy_impala3_compilation():
    engine = create_test_engine("impala3")
    observed = CreateTable(create_partitioned_test_table()).compile(engine)
    # The DATE column type of 'col5' will be replaced with TIMESTAMP.
    expected = ('\nCREATE TABLE mytable (\n\tcol1 STRING, \n\tcol2 TINYINT, '
                '\n\tcol3 INT, \n\tcol4 DOUBLE, \n\tcol5 TIMESTAMP, \n\tcol6 VARCHAR(10)\n)'
                '\nPARTITIONED BY (part_col STRING)\nSTORED AS PARQUET\n'
                "TBLPROPERTIES ('transactional' = 'true', "
                "'transactional_properties' = 'insert_only')\n\n")
    assert expected == str(observed)

def test_sqlalchemy_multiinsert():
    engine = create_test_engine("impala4")
    table = create_simple_test_table()
    # TODO: Creating a non partitioned table as I am not sure about how to insert to
    #       a partitioned table in SQL alchemy
    create_table_stmt = CreateTable(table)

    data = [
        {"col1": "a", "col2": 1, "col3": 1, "col4": 1.0},
        {"col1": "b", "col2": 2, "col3": 3, "col4": 2.0}
    ]
    insert_stmt = insert(table).values(data).compile(engine)
    expected_insert = 'INSERT INTO mytable (col1, col2, col3, col4) VALUES '\
        '(%(col1_m0)s, %(col2_m0)s, %(col3_m0)s, %(col4_m0)s), '\
        '(%(col1_m1)s, %(col2_m1)s, %(col3_m1)s, %(col4_m1)s)'
    assert expected_insert == str(insert_stmt)

    with engine.connect() as conn:
        conn.execute(create_table_stmt)
        try:
            conn.execute(insert_stmt)
            result = conn.execute(select(table.c).order_by(table.c.col1)).fetchall()
            expected_result = [('a', 1, 1, 1.0), ('b', 2, 3, 2.0)]
            assert expected_result == result
        finally:
            table.drop(conn)

def test_pandas_dataframe_to_sql():
    engine = create_test_engine("impala")
    # Creating a sample dataframe to push to the DB.
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]], columns=['a', 'b', 'c'])

    with engine.connect() as conn:
        try:
            df.to_sql('test_table', conn, if_exists='replace', index=False)
            table = pd.read_sql('DESCRIBE test_table', conn)
            columns = table['name'].tolist()
            assert ['a', 'b', 'c'] == columns

        finally:
            try:
                conn.execute(text('DROP TABLE IF EXISTS test_table'))
            except Exception:
                pass



def _initialize_with_version(dialect, version):
    connection = Mock()
    connection.connection.default_db = 'default'
    connection.execute.return_value.scalar.return_value = (
        'impalad version %d.%d.%d-RELEASE RELEASE' % version)
    dialect.initialize(connection)


@pytest.mark.parametrize('dialect_name,expected', [
    ('impala', 'DATE'), ('impala4', 'DATE'), ('impala3', 'TIMESTAMP'),
])
# The connected server version must not change how DATE compiles.
@pytest.mark.parametrize('version', [None, (3, 2, 0), (3, 4, 0), (4, 5, 2)])
def test_date_compilation(dialect_name, expected, version):
    engine = create_test_engine(dialect_name)
    if version is not None:
        _initialize_with_version(engine.dialect, version)
    table = Table('date_types', MetaData(), Column('d', Date),
                  Column('d2', DATE), Column('dt', DateTime), Column('t', Time))
    ddl = str(CreateTable(table).compile(engine))
    assert '\td %s,' % expected in ddl
    assert '\td2 %s,' % expected in ddl
    assert '\tdt TIMESTAMP,' in ddl
    assert '\tt TIMESTAMP' in ddl
    assert str(cast(literal('2000-02-29'), Date).compile(engine)).endswith(
        ' AS %s)' % expected)


def test_dialect_entry_points():
    from impala.sqlalchemy import (ImpalaDialect, Impala3Dialect,
                                   Impala4Dialect)
    assert type(create_test_engine('impala').dialect) is ImpalaDialect
    assert type(create_test_engine('impala3').dialect) is Impala3Dialect
    assert type(create_test_engine('impala4').dialect) is Impala4Dialect


def test_date_ddl_live(request):
    if not request.config.getoption('--connect'):
        pytest.skip('--connect not requested')
    engine = create_test_engine('impala')
    table = Table('date_type_' + uuid.uuid4().hex, MetaData(),
                  Column('d', Date))
    try:
        with engine.connect() as connection:
            version = engine.dialect._get_server_version_info(connection)
            if version < (3, 3):
                pytest.skip('DATE requires Impala >= 3.3')
            table.create(connection)
            ddl = connection.execute(text(
                'SHOW CREATE TABLE %s' % table.name)).scalar()
            assert 'd DATE' in ddl
            assert isinstance(inspect(connection).get_columns(
                table.name)[0]['type'], Date)
    finally:
        with engine.connect() as connection:
            table.drop(connection, checkfirst=True)
        engine.dispose()
