from datetime import datetime
from rest_framework import serializers

from appSM.domain.ipd import validar_periodo_ipd


class V2DailySerializer(serializers.Serializer):
    """Payload para análises diárias baseadas no sensor."""
    sensor_id = serializers.CharField(max_length=11)

class V2MonthlySerializer(serializers.Serializer):
    """Payload para análises mensais baseadas na unidade e no dispositivo (ciclo automático)."""
    unidade_id = serializers.IntegerField(min_value=1)
    # Substituído: agora recebemos o ID do dispositivo para buscar o fechamento no banco
    dispositivo_id = serializers.CharField(max_length=50, required=False)

    def validate(self, attrs):
        # Validações básicas adicionais podem ser inseridas aqui se necessário
        return attrs


class V2PeriodPredictionSerializer(serializers.Serializer):
    unidade_id = serializers.IntegerField(min_value=1)
    resourceId = serializers.IntegerField(min_value=1)
    data_inicio = serializers.DateField()
    data_fim = serializers.DateField()

    def validate(self, attrs):
        if attrs['data_inicio'] > attrs['data_fim']:
            raise serializers.ValidationError('A data final deve ser maior ou igual à data inicial.')
        return attrs


class V2ClassificationHistorySerializer(serializers.Serializer):
    """Payload para o relatorio historico de classificacao."""

    type = serializers.ChoiceField(choices=("daily", "monthly"))
    unidade_id = serializers.IntegerField(min_value=1)
    data_inicio = serializers.DateField(required=False)
    data_fim = serializers.DateField(required=False)
    ano = serializers.IntegerField(min_value=1900, max_value=3000, required=False)
    dispositivo_id = serializers.CharField(max_length=50, required=False)

    def validate(self, attrs):
        tipo = attrs.get("type")

        if tipo == "daily":
            if "data_inicio" not in attrs or "data_fim" not in attrs:
                raise serializers.ValidationError(
                    "data_inicio e data_fim sao obrigatorios para type=daily."
                )
            if attrs["data_inicio"] > attrs["data_fim"]:
                raise serializers.ValidationError("data_inicio deve ser menor ou igual a data_fim.")

        if tipo == "monthly" and "ano" not in attrs:
            raise serializers.ValidationError("ano e obrigatorio para type=monthly.")

        return attrs

class V2ClassificationRangeSerializer(serializers.Serializer):
    """Payload para verificação se o consumo da unidade no dia anterior saiu da faixa verde."""
    unidade_id = serializers.IntegerField(min_value=1)
    reference_period = serializers.DateField(required=False)
    execution_id = serializers.UUIDField(required=False)


class V2IpdEtaMonthlySerializer(serializers.Serializer):
    """Payload para projeção mensal de IPD individual por ETA (ciclo [18/(M-1), 18/M))."""
    sensor_id = serializers.CharField(max_length=11)
    reference_month = serializers.DateField()


class V2IpdGlobalMonthlySerializer(serializers.Serializer):
    """Payload para projeção mensal de IPD global por unidade (ciclo [18/(M-1), 18/M))."""
    unidade_id = serializers.IntegerField(min_value=1)
    reference_month = serializers.DateField()
    recurso_id = serializers.IntegerField(min_value=1, required=False, default=1)


class V2IpdEtaAnnualSerializer(serializers.Serializer):
    """Payload para projeção/consolidação anual de IPD individual por ETA."""
    sensor_id = serializers.CharField(max_length=11)
    year = serializers.IntegerField(min_value=2000, max_value=2100)


class V2IpdGlobalAnnualSerializer(serializers.Serializer):
    """Payload para projeção/consolidação anual de IPD global por unidade."""
    unidade_id = serializers.IntegerField(min_value=1)
    year = serializers.IntegerField(min_value=2000, max_value=2100)
    recurso_id = serializers.IntegerField(min_value=1, required=False, default=1)


class _V2IpdPeriodBaseSerializer(serializers.Serializer):
    """Base compartilhada para validação de janela flexível (28 dias a 12 ciclos [18, 18))."""
    start_date = serializers.DateField()
    end_date = serializers.DateField()

    def validate(self, attrs):
        try:
            validar_periodo_ipd(attrs["start_date"], attrs["end_date"])
        except ValueError as exc:
            raise serializers.ValidationError(str(exc)) from exc
        return attrs


class V2IpdEtaPeriodSerializer(_V2IpdPeriodBaseSerializer):
    """Payload para consolidação/projeção de IPD por período flexível (ETA)."""
    sensor_id = serializers.CharField(max_length=11)


class V2IpdGlobalPeriodSerializer(_V2IpdPeriodBaseSerializer):
    """Payload para consolidação/projeção de IPD por período flexível (Global)."""
    unidade_id = serializers.IntegerField(min_value=1)
    recurso_id = serializers.IntegerField(min_value=1, required=False, default=1)
