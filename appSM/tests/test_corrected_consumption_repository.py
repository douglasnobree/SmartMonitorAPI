import unittest

from sqlalchemy import create_engine, text

from appSM.infrastructure.consumo_repository import ConsumoRepository, _local_today


class CorrectedConsumptionRepositoryTests(unittest.TestCase):
    def test_daily_analysis_composes_active_adjustments_and_observes_reversal(self):
        engine = create_engine('sqlite://')
        today = str(_local_today().date())
        with engine.begin() as connection:
            connection.execute(text('CREATE TABLE SensorData (sensor_id TEXT, data_leitura TEXT, valor REAL)'))
            for table in ('consumption_redistribution_movements', 'data_maintenance_movements'):
                connection.execute(text(f'CREATE TABLE {table} (sensor_id TEXT, data TEXT, delta REAL, active BOOLEAN)'))
            connection.execute(text('INSERT INTO SensorData VALUES (:sensor, :day, 100)'), {'sensor': 's1', 'day': today})
            connection.execute(text('INSERT INTO consumption_redistribution_movements VALUES (:sensor, :day, -40, true)'), {'sensor': 's1', 'day': today})
            connection.execute(text('INSERT INTO consumption_redistribution_movements VALUES (:sensor, :day, 999, false)'), {'sensor': 's1', 'day': today})
            connection.execute(text('INSERT INTO consumption_redistribution_movements VALUES (:sensor, :day, 999, true)'), {'sensor': 'other', 'day': today})
            connection.execute(text('INSERT INTO data_maintenance_movements VALUES (:sensor, :day, 5, true)'), {'sensor': 's1', 'day': today})

        repository = ConsumoRepository(engine)
        self.assertEqual(repository.buscar_historico_diario('s1').iloc[0]['Consumo'], 65)
        with engine.begin() as connection:
            connection.execute(text('UPDATE consumption_redistribution_movements SET active = false'))
        self.assertEqual(repository.buscar_historico_diario('s1').iloc[0]['Consumo'], 105)

    def test_unit_history_reads_already_corrected_reports_without_adding_deltas(self):
        engine = create_engine('sqlite://')
        with engine.begin() as connection:
            connection.execute(text('CREATE TABLE RelatorioDiarioUnidade (id_unidade INT, data TEXT, valor_entrada REAL)'))
            connection.execute(text("INSERT INTO RelatorioDiarioUnidade VALUES (3, '2025-01-02', 65)"))
        result = ConsumoRepository(engine).buscar_historico_mensal_bruto(3, '2025-01-01', '2025-02-01')
        self.assertEqual(result.iloc[0]['Consumo'], 65)
