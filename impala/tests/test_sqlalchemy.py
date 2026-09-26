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
                        Date, DateTime, Time, DECIMAL, inspect)
from sqlalchemy.types import to_instance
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
    # Offline compilation defaults to native DATE (Impala >= 4.0).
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


@pytest.mark.parametrize('dialect_name', ['impala', 'impala4'])
@pytest.mark.parametrize('version', [None, (3, 4, 0), (4, 0, 0), (4, 5, 2)])
def test_date_compilation(dialect_name, version):
    engine = create_test_engine(dialect_name)
    dialect = engine.dialect
    if version is not None:
        connection = Mock()
        connection.connection.default_db = 'default'
        connection.execute.return_value.scalar.return_value = (
            'impalad version %d.%d.%d-RELEASE RELEASE' % version)
        dialect.initialize(connection)
    expected = ('TIMESTAMP' if dialect_name == 'impala' and
                version is not None and version < (4, 0) else 'DATE')
    table = Table('date_types', MetaData(), Column('d', Date),
                  Column('dt', DateTime), Column('t', Time))
    ddl = str(CreateTable(table).compile(engine))
    assert '\td %s,' % expected in ddl
    assert '\tdt TIMESTAMP,' in ddl
    assert '\tt TIMESTAMP' in ddl
    assert str(cast(literal('2000-02-29'), Date).compile(engine)).endswith(
        ' AS %s)' % expected)


@pytest.mark.parametrize('version', [(3, 4, 0), (4, 0, 0), (4, 5, 2)])
def test_date_server_version_initialization(version):
    dialect = create_test_engine('impala').dialect
    connection = Mock()
    connection.connection.default_db = 'analytics'
    connection.execute.return_value.scalar.return_value = (
        'impalad version %d.%d.%d-RELEASE RELEASE' % version)
    dialect.initialize(connection)
    assert dialect.server_version_info == version
    assert dialect.default_schema_name == 'analytics'


@pytest.mark.parametrize('dialect_name', ['impala', 'impala4'])
@pytest.mark.parametrize('precision,scale', [
    (38, 18), (10, 0), (18, None), (None, None),
])
def test_decimal_reflection(dialect_name, precision, scale):
    dialect = create_test_engine(dialect_name).dialect
    connection = Mock()
    result = connection.execute.return_value
    result.cursor.description = [
        ('numbers.amount', 'DECIMAL', None, None, precision, scale, None),
        ('numbers.whole', 'DECIMAL', None, None, 10, 0, None),
        ('numbers.id', 'INT', None, None, None, None, None),
    ]
    columns = dialect.get_columns(connection, 'numbers', schema='default')
    # Inspector also converts bare type classes to instances. Check the
    # metadata first, so the negative control fails on the lost qualifiers.
    amount = to_instance(columns[0]['type'])
    assert (amount.precision, amount.scale) == (precision, scale)
    whole = to_instance(columns[1]['type'])
    assert (whole.precision, whole.scale) == (10, 0)
    assert isinstance(columns[0]['type'], DECIMAL)
    assert isinstance(columns[1]['type'], DECIMAL)
    assert columns[0]['type'] is not columns[1]['type']
    assert columns[2]['type'] is INT
    assert [col['name'] for col in columns] == ['amount', 'whole', 'id']
    assert all(col['nullable'] and not col['autoincrement'] for col in columns)
    assert str(connection.execute.call_args.args[0]) == (
        'SELECT * FROM default.numbers LIMIT 0')
    result.fetchall.assert_called_once_with()


def test_date_ddl_live(request):
    if not request.config.getoption('--connect'):
        pytest.skip('--connect not requested')
    engine = create_test_engine('impala')
    table = Table('date_type_' + uuid.uuid4().hex, MetaData(),
                  Column('d', Date))
    try:
        with engine.connect() as connection:
            version = engine.dialect._get_server_version_info(connection)
            if version < (4, 0):
                pytest.skip('Native DATE requires Impala >= 4.0')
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


@pytest.mark.parametrize('dialect_name', ['impala', 'impala4'])
def test_decimal_reflection_live(request, dialect_name):
    if not request.config.getoption('--connect'):
        pytest.skip('--connect not requested')
    engine = create_test_engine(dialect_name)
    table_name = 'decimal_type_' + uuid.uuid4().hex
    try:
        with engine.connect() as connection:
            # Native DDL isolates reflection from the SQLAlchemy type compiler.
            connection.execute(text(
                'CREATE TABLE %s (amount DECIMAL(38,18), whole DECIMAL(10,0))'
                % table_name))
            result = connection.execute(text(
                'SELECT * FROM %s LIMIT 0' % table_name))
            description = result.cursor.description
            result.fetchall()
            assert [(col[4], col[5]) for col in description] == [(38, 18), (10, 0)]
            columns = inspect(connection).get_columns(table_name)
            assert [(col['type'].precision, col['type'].scale)
                    for col in columns] == [(38, 18), (10, 0)]
    finally:
        with engine.connect() as connection:
            connection.execute(text('DROP TABLE IF EXISTS %s' % table_name))
        engine.dispose()
