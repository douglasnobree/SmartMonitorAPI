from django.contrib import admin
from django.urls import path
from rest_framework import permissions
from drf_yasg.views import get_schema_view
from drf_yasg import openapi
from rest_framework_simplejwt.views import (
    TokenObtainPairView,
    TokenRefreshView,
)

from appSM.api.views import (
    V2PredicaoDiaria,
    V2PredicaoMensal,
    V2PredicaoPeriodo,
    V2AnaliseEstatisticaDiaria,
    V2AnaliseEstatisticaMensal,
    V2ClassificationHistory,
    V2DadosBandas,
    ClassificacaoPH,
    V2ClassificationRange,
    V2IpdEtaMonthlyView,
    V2IpdGlobalMonthlyView,
    V2IpdEtaAnnualView,
    V2IpdGlobalAnnualView,
    V2IpdEtaPeriodView,
    V2IpdGlobalPeriodView,
)


schema_view = get_schema_view(
    openapi.Info(
        title="Smart Monitor API",
        default_version='v1',        description="API do projeto Smart Monitor para análise e predição de consumo de água.\n\n"
                   "Esta API oferece serviços para:\n"
                   "- Classificação do consumo atual em categorias baseadas em bandas de Bollinger\n"
                   "- Obtenção de dados estatísticos completos para análise\n"
                   "- Predição de consumo futuro utilizando modelos de aprendizado de máquina\n\n"
                   "A v1 mantém o contrato legado com payload completo; a v2 usa filtros e consulta banco externo read-only.\n\n"
                   "Todas as rotas requerem autenticação JWT, que pode ser obtida através do endpoint /token/",
        terms_of_service="https://resourcify.com.br/",
        contact=openapi.Contact(email="RESOURCIFYLTDA@GMAIL.COM"),
        license=openapi.License(name="BSD License"),
    ),
    public=True,
    permission_classes=(permissions.AllowAny,),
)

urlpatterns = [
    # Rotas da api
    path('admin', admin.site.urls),

    # Root URL - Redirect to Swagger documentation
    path('', schema_view.with_ui('swagger', cache_timeout=0), name='api-root'),
    
    # Rotas v2
    path('v2/prediction/daily', V2PredicaoDiaria.as_view(), name='v2-predicao-consumo-diario'),
    path('v2/prediction/monthly', V2PredicaoMensal.as_view(), name='v2-predicao-consumo-mensal'),
    path('v2/prediction/period', V2PredicaoPeriodo.as_view(), name='v2-predicao-consumo-periodo'),
    path('v2/statistic/daily', V2AnaliseEstatisticaDiaria.as_view(), name='v2-classificacao-consumo-diaria'),
    path('v2/statistic/monthly', V2AnaliseEstatisticaMensal.as_view(), name='v2-classificacao-consumo-mensal'),
    path('v2/statistic/data', V2DadosBandas.as_view(), name='v2-dados-bandas'),
    path('v2/classification/history', V2ClassificationHistory.as_view(), name='v2-classification-history'),
    path('v2/classification/range', V2ClassificationRange.as_view(), name='v2-classification-range'),
    path('ipd/eta/monthly', V2IpdEtaMonthlyView.as_view(), name='ipd-eta-monthly'),
    path('ipd/global/monthly', V2IpdGlobalMonthlyView.as_view(), name='ipd-global-monthly'),
    path('ipd/eta/annual', V2IpdEtaAnnualView.as_view(), name='ipd-eta-annual'),
    path('ipd/global/annual', V2IpdGlobalAnnualView.as_view(), name='ipd-global-annual'),
    path('ipd/eta/period', V2IpdEtaPeriodView.as_view(), name='ipd-eta-period'),
    path('ipd/global/period', V2IpdGlobalPeriodView.as_view(), name='ipd-global-period'),

    
    # Rota de classificação de pH
    path('classify/ph', ClassificacaoPH.as_view(), name='classificacao-ph'),
    
    # Swagger e autenticação
    path('token', TokenObtainPairView.as_view(), name='token_obtain_pair'),
    #path('api/token/refresh/', TokenRefreshView.as_view(), name='token_refresh'),

    # Documentação da API
    path('swagger', schema_view.with_ui('swagger', cache_timeout=0), name='schema-swagger-ui'),
    path('redoc', schema_view.with_ui('redoc', cache_timeout=0), name='schema-redoc'),
    
]
