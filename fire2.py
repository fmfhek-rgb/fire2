"""
PROJECT: FIRE UNIVERSE V3 - Professional Edition (Final Robust)
금융공학 기반 은퇴 시뮬레이션 엔진 + AI 포트폴리오 분석 (모델 자동 탐색 기능 탑재)
"""

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import yfinance as yf
from datetime import datetime, date
from scipy import stats
from dataclasses import dataclass
from typing import Tuple, List, Optional
import warnings
import os

# [안전장치] AI 라이브러리 임포트 확인
try:
    import google.generativeai as genai
    HAS_GEMINI = True
except ImportError:
    HAS_GEMINI = False

warnings.filterwarnings('ignore')

# ========================================
# 1. Configuration
# ========================================
st.set_page_config(
    page_title="FIRE UNIVERSE V3 Pro",
    page_icon="🔥",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Enhanced Dark Mode Styling
st.markdown("""
<style>
    .stApp { 
        background-color: #0E1117; 
        color: #FAFAFA; 
        font-family: 'Pretendard', -apple-system, sans-serif; 
    }
    section[data-testid="stSidebar"] { 
        background-color: #161B26; 
        border-right: 1px solid #2D3748; 
    }
    
    .metric-card { 
        background: linear-gradient(135deg, #1E2330 0%, #252C3D 100%);
        border: 1px solid #2D3748; 
        border-radius: 12px; 
        padding: 24px; 
        margin-bottom: 20px; 
        box-shadow: 0 8px 16px rgba(0,0,0,0.4);
    }
    
    .stButton>button {
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        border-radius: 8px;
        padding: 12px 24px;
        font-weight: 600;
        transition: all 0.3s;
    }
    .stButton>button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    
    h1, h2, h3 { 
        background: linear-gradient(90deg, #FF6B6B, #FFA500);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        font-weight: 700;
    }
    
    .success-box {
        background-color: #1B4332;
        border-left: 4px solid #00E676;
        padding: 16px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .warning-box {
        background-color: #4A3319;
        border-left: 4px solid #FFA500;
        padding: 16px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .danger-box {
        background-color: #4A1919;
        border-left: 4px solid #FF5252;
        padding: 16px;
        border-radius: 8px;
        margin: 10px 0;
    }
    
    .withdrawal-section {
        background: linear-gradient(135deg, #2D1B4E 0%, #1E2749 100%);
        border: 2px solid #667eea;
        border-radius: 12px;
        padding: 24px;
        margin-top: 30px;
    }
    
    .ai-analysis-box {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
        border: 2px solid #0f3460;
        border-radius: 12px;
        padding: 24px;
        margin: 20px 0;
        box-shadow: 0 8px 24px rgba(15, 52, 96, 0.3);
    }
    
    .stock-card {
        background: linear-gradient(135deg, #2d3436 0%, #1e272e 100%);
        border: 1px solid #3d4852;
        border-radius: 10px;
        padding: 20px;
        margin: 15px 0;
    }
</style>
""", unsafe_allow_html=True)

# ========================================
# 2. Data Classes & Logic
# ========================================
@dataclass
class SimulationConfig:
    initial_assets: float
    annual_return: float
    volatility: float
    inflation: float
    withdrawal_rate: float
    years: int
    num_simulations: int = 10000
    
@dataclass
class SimulationResult:
    paths: np.ndarray
    success_count: int
    success_rate: float
    final_balances: np.ndarray
    statistics: dict

class ReturnGenerator:
    def __init__(self, annual_return: float, volatility: float):
        self.annual_return = annual_return
        self.volatility = volatility
    def generate(self, n_years: int, n_simulations: int) -> np.ndarray:
        raise NotImplementedError

class NormalReturnGenerator(ReturnGenerator):
    def generate(self, n_years: int, n_simulations: int) -> np.ndarray:
        return np.random.normal(self.annual_return / 100, self.volatility / 100, size=(n_simulations, n_years))

class FatTailReturnGenerator(ReturnGenerator):
    def __init__(self, annual_return: float, volatility: float, df: int = 5):
        super().__init__(annual_return, volatility)
        self.df = df
    def generate(self, n_years: int, n_simulations: int) -> np.ndarray:
        t_samples = stats.t.rvs(df=self.df, size=(n_simulations, n_years))
        scale_factor = self.volatility / 100 / np.sqrt(self.df / (self.df - 2))
        return self.annual_return / 100 + t_samples * scale_factor

class RegimeSwitchingGenerator(ReturnGenerator):
    def __init__(self, bull_return=12.0, bull_vol=10.0, bear_return=-5.0, bear_vol=25.0, bull_to_bear=0.1, bear_to_bull=0.3):
        self.bull_return = bull_return / 100
        self.bull_vol = bull_vol / 100
        self.bear_return = bear_return / 100
        self.bear_vol = bear_vol / 100
        self.p_bull_to_bear = bull_to_bear
        self.p_bear_to_bull = bear_to_bull
    def generate(self, n_years: int, n_simulations: int) -> np.ndarray:
        returns = np.zeros((n_simulations, n_years))
        for sim in range(n_simulations):
            state = 1
            for year in range(n_years):
                if state == 1:
                    returns[sim, year] = np.random.normal(self.bull_return, self.bull_vol)
                    if np.random.rand() < self.p_bull_to_bear: state = 0
                else:
                    returns[sim, year] = np.random.normal(self.bear_return, self.bear_vol)
                    if np.random.rand() < self.p_bear_to_bull: state = 1
        return returns

class BootstrapReturnGenerator:
    def __init__(self, historical_returns: np.ndarray):
        self.historical_returns = historical_returns
    def generate(self, n_years: int, n_simulations: int) -> np.ndarray:
        n_historical = len(self.historical_returns)
        returns = np.zeros((n_simulations, n_years))
        for sim in range(n_simulations):
            indices = np.random.choice(n_historical, size=n_years, replace=True)
            returns[sim, :] = self.historical_returns[indices]
        return returns

class RetirementSimulator:
    def __init__(self, config: SimulationConfig, return_generator: ReturnGenerator):
        self.config = config
        self.return_generator = return_generator
    def run(self) -> SimulationResult:
        returns = self.return_generator.generate(self.config.years, self.config.num_simulations)
        paths = np.zeros((self.config.num_simulations, self.config.years + 1))
        paths[:, 0] = self.config.initial_assets
        initial_withdrawal = self.config.initial_assets * (self.config.withdrawal_rate / 100)
        success_count = 0
        for sim in range(self.config.num_simulations):
            balance = self.config.initial_assets
            real_withdrawal = initial_withdrawal
            for year in range(self.config.years):
                balance = balance * (1 + returns[sim, year])
                balance = balance - real_withdrawal
                real_withdrawal *= (1 + self.config.inflation / 100)
                if balance < 0: balance = 0
                paths[sim, year + 1] = balance
            if paths[sim, -1] > 0: success_count += 1
        final_balances = paths[:, -1]
        statistics = {
            'mean_final': np.mean(final_balances), 'median_final': np.median(final_balances),
            'percentile_5': np.percentile(final_balances, 5), 'percentile_95': np.percentile(final_balances, 95)
        }
        return SimulationResult(paths, success_count, (success_count/self.config.num_simulations)*100, final_balances, statistics)

class StressTester:
    @staticmethod
    def run_stress_test(config: SimulationConfig, crash_scenarios: List[Tuple[str, float]]) -> dict:
        results = {}
        for name, crash_magnitude in crash_scenarios:
            generator = NormalReturnGenerator(config.annual_return, config.volatility)
            returns = generator.generate(config.years, config.num_simulations)
            returns[:, 0] = crash_magnitude
            paths = np.zeros((config.num_simulations, config.years + 1))
            paths[:, 0] = config.initial_assets
            initial_withdrawal = config.initial_assets * (config.withdrawal_rate / 100)
            success_count = 0
            for sim in range(config.num_simulations):
                balance = config.initial_assets
                real_withdrawal = initial_withdrawal
                for year in range(config.years):
                    balance = balance * (1 + returns[sim, year])
                    balance = balance - real_withdrawal
                    real_withdrawal *= (1 + config.inflation / 100)
                    if balance < 0: balance = 0
                    paths[sim, year + 1] = balance
                if paths[sim, -1] > 0: success_count += 1
            results[name] = {
                'success_rate': (success_count / config.num_simulations) * 100,
                'mean_final': np.mean(paths[:, -1])
            }
        return results

# ========================================
# Gemini AI Analysis Functions (Auto-Fallback) - 수정됨
# ========================================
def generate_content_safe(prompt: str, api_key: str):
    """
    [안전장치] AI 모델 자동 탐색 및 재시도 함수
    1. gemini-1.5-flash-latest (최신 안정화 버전) 시도
    2. 실패 시 gemini-pro (구형 안정화 버전) 시도
    3. 실패 시 사용 가능한 모델 목록에서 첫 번째 모델 자동 선택
    """
    if not HAS_GEMINI:
        return "❌ google-generativeai 라이브러리가 설치되지 않았습니다. 터미널에 'pip install -U google-generativeai'를 실행하세요."

    try:
        genai.configure(api_key=api_key)
        
        # 1차 시도: 최신 안정화 모델
        model_name = 'gemini-1.5-flash-latest'
        try:
            model = genai.GenerativeModel(model_name)
            response = model.generate_content(prompt)
            return response.text
        except Exception as e1:
            # 2차 시도: 구형 안정화 모델
            try:
                model = genai.GenerativeModel('gemini-pro')
                response = model.generate_content(prompt)
                return response.text
            except Exception as e2:
                # 3차 시도: 사용 가능한 아무 모델이나 찾아서 실행
                try:
                    available_models = [m.name for m in genai.list_models() if 'generateContent' in m.supported_generation_methods]
                    if available_models:
                        fallback_model = available_models[0]
                        st.warning(f"⚠️ 기본 모델 연결 실패. 사용 가능한 모델({fallback_model})로 실행합니다.")
                        model = genai.GenerativeModel(fallback_model)
                        response = model.generate_content(prompt)
                        return response.text
                    else:
                        return f"❌ 사용 가능한 Gemini 모델을 찾을 수 없습니다. API 키 권한을 확인해주세요."
                except Exception as e3:
                    return f"❌ 모든 모델 연결 실패: {str(e3)}\n\n💡 팁: API 키가 올바른지 확인하거나, 라이브러리를 업데이트하세요."
    except Exception as e:
        return f"❌ API 설정 오류: {str(e)}"

def get_stock_fundamentals(ticker: str) -> dict:
    """개별 주식의 기본 정보 수집"""
    try:
        stock = yf.Ticker(ticker)
        info = stock.info
        hist = stock.history(period="1y")
        
        # 데이터가 없는 경우 처리
        if hist.empty:
            return None

        current_price = info.get('currentPrice', hist['Close'].iloc[-1])
        
        fundamentals = {
            'ticker': ticker,
            'name': info.get('longName', ticker),
            'sector': info.get('sector', 'N/A'),
            'industry': info.get('industry', 'N/A'),
            'market_cap': info.get('marketCap', 0),
            'pe_ratio': info.get('trailingPE', 0),
            'forward_pe': info.get('forwardPE', 0),
            'pb_ratio': info.get('priceToBook', 0),
            'dividend_yield': info.get('dividendYield', 0) * 100 if info.get('dividendYield') else 0,
            'beta': info.get('beta', 0),
            'avg_volume': info.get('averageVolume', 0),
            'current_price': current_price,
            '52w_high': info.get('fiftyTwoWeekHigh', 0),
            '52w_low': info.get('fiftyTwoWeekLow', 0),
            'year_return': ((hist['Close'].iloc[-1] / hist['Close'].iloc[0]) - 1) * 100 if len(hist) > 0 else 0,
            'volatility': hist['Close'].pct_change().std() * np.sqrt(252) * 100 if len(hist) > 0 else 0
        }
        return fundamentals
    except Exception as e:
        st.warning(f"{ticker} 데이터 수집 실패: {str(e)}")
        return None

def analyze_portfolio_with_gemini(api_key, portfolio_data: dict, individual_stocks: list) -> str:
    """Gemini를 사용한 포트폴리오 종합 분석"""
    
    # 포트폴리오 데이터 문자열 생성
    portfolio_summary = f"""
포트폴리오 구성:
- 총 종목 수: {len(individual_stocks)}개
- 총 투자금: {portfolio_data.get('initial_capital', 0):,.0f}만원
- 백테스팅 기간: {portfolio_data.get('start_date', 'N/A')} ~ {portfolio_data.get('end_date', 'N/A')}
- 최종 평가액: {portfolio_data.get('final_value', 0):,.0f}만원
- 총 수익률: {portfolio_data.get('total_return', 0):.2f}%
- CAGR: {portfolio_data.get('cagr', 0):.2f}%
- 변동성: {portfolio_data.get('volatility', 0):.2f}%
- MDD: {portfolio_data.get('mdd', 0):.2f}%

종목별 구성:
"""
    
    for stock in individual_stocks:
        if stock:
            portfolio_summary += f"""
[{stock['ticker']}] {stock['name']}
- 섹터: {stock['sector']} / 산업: {stock['industry']}
- 비중: {stock['weight']}%
- 시가총액: ${stock['market_cap']:,.0f}
- PER: {stock['pe_ratio']:.2f} / PBR: {stock['pb_ratio']:.2f}
- 배당수익률: {stock['dividend_yield']:.2f}%
- 베타: {stock['beta']:.2f}
- 1년 수익률: {stock['year_return']:.2f}%
- 변동성: {stock['volatility']:.2f}%
"""
    
    prompt = f"""
당신은 전문 금융 애널리스트입니다. 다음 은퇴 포트폴리오를 상세히 분석해주세요.

{portfolio_summary}

다음 항목에 대해 전문적이고 구체적인 분석을 제공해주세요:

1. **포트폴리오 종합 평가** (5점 척도)
   - 분산 투자 적정성
   - 위험 대비 수익률
   - 은퇴 포트폴리오 적합성

2. **강점 분석**
   - 현재 포트폴리오의 주요 강점 3가지
   - 각 강점에 대한 구체적 근거

3. **개선 필요 사항**
   - 보완이 필요한 부분 3가지
   - 구체적인 개선 방안

4. **섹터/산업 분석**
   - 섹터 분산 평가
   - 과도하게 집중된 영역
   - 보완이 필요한 섹터

5. **리스크 분석**
   - 주요 리스크 요인
   - 시장 변동성 대응 능력
   - 베타 분석 및 시장 민감도

6. **은퇴 포트폴리오 관점 조언**
   - 인출 전략 적합성
   - 장기 보유 안정성
   - 배당 수익 안정성

7. **구체적 실행 계획**
   - 즉시 실행 가능한 개선안 3가지
   - 우선순위별 제시

한국어로 전문적이면서도 이해하기 쉽게 작성해주세요.
각 섹션은 명확히 구분하고, 구체적인 숫자와 근거를 포함해주세요.
"""
    
    return generate_content_safe(prompt, api_key)

def analyze_individual_stock_with_gemini(api_key, stock_data: dict) -> str:
    """Gemini를 사용한 개별 주식 분석"""
    
    prompt = f"""
당신은 전문 주식 애널리스트입니다. 다음 종목을 심층 분석해주세요.

종목명: [{stock_data['ticker']}] {stock_data['name']}
섹터: {stock_data['sector']}
산업: {stock_data['industry']}

재무 지표:
- 시가총액: ${stock_data['market_cap']:,.0f}
- 현재 주가: ${stock_data['current_price']:.2f}
- 52주 최고가: ${stock_data['52w_high']:.2f}
- 52주 최저가: ${stock_data['52w_low']:.2f}
- PER: {stock_data['pe_ratio']:.2f}
- Forward PER: {stock_data['forward_pe']:.2f}
- PBR: {stock_data['pb_ratio']:.2f}
- 배당수익률: {stock_data['dividend_yield']:.2f}%
- 베타: {stock_data['beta']:.2f}
- 1년 수익률: {stock_data['year_return']:.2f}%
- 변동성: {stock_data['volatility']:.2f}%
- 평균 거래량: {stock_data['avg_volume']:,.0f}

다음 항목을 분석해주세요:

1. **종목 개요** (3-4줄)
   - 기업의 핵심 사업 및 경쟁력

2. **밸류에이션 분석**
   - PER, PBR 적정성 평가
   - 동종 업계 대비 평가
   - 고평가/저평가 여부

3. **투자 매력도** (5점 척도)
   - 성장성: ⭐⭐⭐⭐⭐
   - 안정성: ⭐⭐⭐⭐⭐
   - 배당성: ⭐⭐⭐⭐⭐
   - 종합 평가 및 근거

4. **강점 & 약점**
   - 주요 강점 2-3가지
   - 주요 약점/리스크 2-3가지

5. **은퇴 포트폴리오 적합성**
   - 장기 보유 적합도
   - 안정적 현금흐름 제공 여부
   - 추천 포트폴리오 비중

6. **향후 전망 및 투자 의견**
   - 단기(6개월) 전망
   - 중장기(2-3년) 전망
   - BUY / HOLD / SELL 의견 및 근거

한국어로 전문적이고 구체적으로 작성해주세요.
"""
    
    return generate_content_safe(prompt, api_key)

# ========================================
# 3. Sidebar
# ========================================
with st.sidebar:
    st.title("🔥 FIRE UNIVERSE")
    st.caption("Professional Edition")
    st.markdown("---")
    
    # Gemini API 키 입력
    st.subheader("🤖 AI 분석 설정")
    gemini_api_key = st.text_input(
        "Gemini API Key", 
        type="password",
        help="Google AI Studio에서 발급받은 API 키를 입력하세요"
    )
    
    if gemini_api_key:
        st.success("✅ API 키 설정 완료")
        st.session_state['gemini_api_key'] = gemini_api_key
    else:
        st.warning("⚠️ AI 분석을 사용하려면 API 키가 필요합니다")
    
    st.markdown("---")
    
    current_age = st.number_input("현재 나이", 0, 100, 30, key="profile_age")
    retirement_age = st.number_input("은퇴 목표 나이", current_age+1, 100, 60, key="profile_retire")
    life_expectancy = st.number_input("기대 수명", retirement_age+1, 120, 95, key="profile_life")
    st.markdown("---")
    st.info(f"**설정 요약**\n적립 기간: {retirement_age - current_age}년\n은퇴 후: {life_expectancy - retirement_age}년")

# ========================================
# 4. Main Tabs
# ========================================
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🔮 은퇴 시뮬레이션", 
    "🎲 4% 룰 검증 (Monte Carlo)",
    "📊 민감도 분석",
    "🧪 전략 백테스팅",
    "🤖 AI 포트폴리오 분석"
])

# --------------------------------------------------------------------------------
# [TAB 1] Retirement Simulation
# --------------------------------------------------------------------------------
with tab1:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("📈 PHASE 1: 적립 단계 (Accumulation)")
    c1, c2, c3, c4 = st.columns(4)
    with c1: start_assets = st.number_input("현재 자산 (만원)", value=5000, step=100, key="acc_start")
    with c2: monthly_contrib = st.number_input("월 납입금 (만원)", value=300, step=10, key="acc_monthly")
    with c3: exp_return_acc = st.number_input("연평균 수익률 (%)", value=7.0, step=0.1, format="%.2f", key="acc_return_widget")
    with c4: target_amount = st.number_input("목표 금액 (만원)", value=50000, step=1000, key="acc_target")
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("💰 적립 시뮬레이션 실행", key="btn_acc"):
        years_acc = retirement_age - current_age
        months_acc = int(years_acc * 12)
        r_month = exp_return_acc / 12 / 100
        
        ages_acc = []
        dates_acc = []
        values_acc = []
        principals_acc = []
        
        curr_val = start_assets
        curr_principal = start_assets
        today = datetime.today()
        
        for m in range(months_acc + 1):
            future_date = today + pd.DateOffset(months=m)
            ages_acc.append(current_age + m/12)
            dates_acc.append(future_date)
            values_acc.append(curr_val)
            principals_acc.append(curr_principal)
            
            curr_val = curr_val * (1 + r_month) + monthly_contrib
            curr_principal += monthly_contrib

        final_retirement_assets = values_acc[-1]
        st.session_state['retirement_assets'] = final_retirement_assets
      
        fig_acc = go.Figure()
        fig_acc.add_trace(go.Scatter(
            x=dates_acc, y=values_acc, mode='lines', name='총 자산',
            line=dict(color='#00E676', width=3), fill='tozeroy', fillcolor='rgba(0, 230, 118, 0.1)',
            hovertemplate='<b>%{x|%Y년 %m월}</b><br>총 자산: ₩%{y:,.0f}만원<extra></extra>'
        ))
        fig_acc.add_trace(go.Scatter(
            x=dates_acc, y=principals_acc, mode='lines', name='투자 원금',
            line=dict(color='#FAFAFA', width=2, dash='dot'),
            hovertemplate='<b>%{x|%Y년 %m월}</b><br>원금: ₩%{y:,.0f}만원<extra></extra>'
        ))
        fig_acc.add_hline(y=target_amount, line_dash="dash", line_color="#FF5252", annotation_text=f"목표: {target_amount:,}만원")
        fig_acc.update_layout(
            title={'text': f"자산 성장 곡선 ({current_age}세 → {retirement_age}세)", 'x': 0.5, 'xanchor': 'center'},
            template="plotly_dark", height=600, hovermode="x unified",
            xaxis=dict(title="시간", rangeslider=dict(visible=True, thickness=0.05), type="date"),
            yaxis=dict(title="금액 (만원)", tickformat=",", gridcolor="#2D3748"),
            plot_bgcolor="#0E1117", paper_bgcolor="#0E1117"
        )
        st.plotly_chart(fig_acc, use_container_width=True)

        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        total_invested = principals_acc[-1]
        total_profit = final_retirement_assets - total_invested
        with col_m1: st.metric("은퇴 시점 총 자산", f"₩{final_retirement_assets:,.0f}만원")
        with col_m2: st.metric("총 투자 원금", f"₩{total_invested:,.0f}만원")
        with col_m3: st.metric("순수익", f"₩{total_profit:,.0f}만원", delta=f"+{(total_profit/total_invested)*100:.1f}%")
        with col_m4: st.metric("목표 달성률", f"{(final_retirement_assets/target_amount)*100:.1f}%")

        st.subheader("📋 연도별 자산 증가 추이")
        df_acc = pd.DataFrame({"날짜": dates_acc, "나이": ages_acc, "총 자산": values_acc, "투자 원금": principals_acc})
        df_yearly = df_acc.iloc[::12, :].copy()
        df_yearly['순수익'] = df_yearly['총 자산'] - df_yearly['투자 원금']
        df_yearly['누적 수익률'] = (df_yearly['순수익'] / df_yearly['투자 원금']) * 100
        
        df_show = pd.DataFrame()
        df_show['나이'] = df_yearly['나이'].apply(lambda x: f"{int(x)}세")
        df_show['예상 시기'] = df_yearly['날짜'].dt.strftime('%Y년')
        df_show['총 자산 (만원)'] = df_yearly['총 자산'].apply(lambda x: f"{x:,.0f}")
        df_show['투자 원금 (만원)'] = df_yearly['투자 원금'].apply(lambda x: f"{x:,.0f}")
        df_show['누적 수익률 (%)'] = df_yearly['누적 수익률'].apply(lambda x: f"{x:+.1f}%")
        st.dataframe(df_show.set_index("나이"), use_container_width=True, height=400)

    st.markdown("---")

    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("📉 PHASE 2: 인출 단계 (Withdrawal)")
    
    if 'retirement_assets' not in st.session_state:
        st.warning("⚠️ 먼저 적립 단계 시뮬레이션을 실행해주세요.")
        st.session_state['retirement_assets'] = 50000
    
    retirement_assets = st.session_state['retirement_assets']
    
    c1, c2, c3 = st.columns(3)
    with c1: st.metric("은퇴 시점 자산", f"₩{retirement_assets:,.0f}만원")
    with c2: exp_return_retire = st.number_input("은퇴 후 연평균 수익률 (%)", value=4.0, step=0.1, format="%.2f", key="retire_return")
    with c3: inflation_rate = st.number_input("물가상승률 (%)", value=2.5, step=0.1, format="%.2f", key="retire_inflation")
    
    col_w1, col_w2 = st.columns(2)
    with col_w1:
        withdrawal_rate_phase2 = st.slider("연간 인출률 (%)", 2.0, 6.0, 4.0, 0.1, format="%.1f%%", key="withdraw_rate_slider")
    with col_w2:
        apply_inflation = st.checkbox("✅ 인플레이션 조정 적용", value=True)
    
    annual_withdrawal_p2 = retirement_assets * (withdrawal_rate_phase2 / 100)
    monthly_withdrawal_p2 = annual_withdrawal_p2 / 12
    st.info(f"**💰 인출 정보** | 연간: {annual_withdrawal_p2:,.0f} 만원 | 월간: {monthly_withdrawal_p2:,.0f} 만원")
    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("💸 인출 시뮬레이션 실행", key="btn_withdraw"):
        years_retire = life_expectancy - retirement_age
        months_retire = int(years_retire * 12)
        r_month_retire = exp_return_retire / 12 / 100
        
        dates_retire = []
        values_retire = []
        withdrawal_history = []
        
        curr_val = retirement_assets
        retire_start_date = datetime.today() + pd.DateOffset(years=(retirement_age - current_age))
        current_monthly_withdrawal = monthly_withdrawal_p2
        
        for m in range(months_retire + 1):
            future_date = retire_start_date + pd.DateOffset(months=m)
            dates_retire.append(future_date)
            values_retire.append(max(curr_val, 0))
            withdrawal_history.append(current_monthly_withdrawal)
            
            curr_val = curr_val * (1 + r_month_retire)
            curr_val = curr_val - current_monthly_withdrawal
            if apply_inflation and (m + 1) % 12 == 0:
                current_monthly_withdrawal *= (1 + inflation_rate / 100)
            if curr_val < 0: curr_val = 0

        fig_retire = make_subplots(rows=2, cols=1, subplot_titles=('잔여 자산 추이', '월 인출액 추이'), vertical_spacing=0.15, row_heights=[0.6, 0.4])
        fig_retire.add_trace(go.Scatter(
            x=dates_retire, y=values_retire, mode='lines', name='잔여 자산',
            line=dict(color='#FF6B6B', width=3), fill='tozeroy', fillcolor='rgba(255, 107, 107, 0.1)',
            hovertemplate='<b>%{x|%Y년 %m월}</b><br>잔여 자산: ₩%{y:,.0f}만원<extra></extra>'
        ), row=1, col=1)
        fig_retire.add_trace(go.Scatter(
            x=dates_retire, y=withdrawal_history, mode='lines', name='월 인출액',
            line=dict(color='#29B6F6', width=2),
            hovertemplate='<b>%{x|%Y년 %m월}</b><br>인출액: ₩%{y:,.0f}만원<extra></extra>'
        ), row=2, col=1)
        fig_retire.add_hline(y=0, line_dash="solid", line_color="#2D3748", annotation_text="자산 고갈선", row=1, col=1)
        fig_retire.update_layout(title={'text': f"은퇴 자산 인출 분석 ({retirement_age}세 → {life_expectancy}세)", 'x': 0.5, 'xanchor': 'center'}, template="plotly_dark", height=900, hovermode="x unified", plot_bgcolor="#0E1117", paper_bgcolor="#0E1117", showlegend=False)
        st.plotly_chart(fig_retire, use_container_width=True)

        final_balance = values_retire[-1]
        col_a1, col_a2, col_a3, col_a4 = st.columns(4)
        with col_a1: st.metric("최종 잔액", f"₩{final_balance:,.0f}만원")
        with col_a2: st.metric("총 인출액", f"₩{sum(withdrawal_history):,.0f}만원")
        with col_a3: st.metric("인출률", f"{withdrawal_rate_phase2:.1f}%/년")
        with col_a4:
            if final_balance > 0: st.success("✅ 자산 유지 성공")
            else: st.error("⚠️ 자산 고갈")

# --------------------------------------------------------------------------------
# [TAB 2] Trinity Study 4% Rule Monte Carlo
# --------------------------------------------------------------------------------
with tab2:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.header("🎲 Trinity Study 기반 4% 룰 검증")
    st.markdown('</div>', unsafe_allow_html=True)

    if 'retirement_assets' in st.session_state:
        default_assets = st.session_state['retirement_assets']
        st.success(f"✅ 적립 단계 결과 연동됨: {default_assets:,.0f}만원")
    else:
        default_assets = 50000

    col1, col2, col3 = st.columns(3)
    with col1:
        mc_initial_assets = st.number_input("초기 자산 (만원)", min_value=1000, value=int(default_assets), step=1000, key="mc_assets")
        mc_annual_return = st.number_input("연평균 수익률 (%)", value=7.0, step=0.1, format="%.2f", key="mc_return")
        mc_volatility = st.number_input("변동성 (%)", value=12.0, step=0.5, format="%.2f", key="mc_vol")
    with col2:
        mc_inflation = st.number_input("물가상승률 (%)", value=2.5, step=0.1, format="%.2f", key="mc_inflation")
        mc_years = st.number_input("은퇴 기간 (년)", min_value=10, max_value=50, value=30, step=1, key="mc_years")
        mc_withdrawal_rate = st.slider("인출률 (%)", 2.0, 8.0, 4.0, 0.1, format="%.1f%%", key="mc_withdrawal")
    with col3:
        mc_simulations = st.selectbox("시뮬레이션 횟수", options=[1000, 5000, 10000], index=1, key="mc_sims")
        return_model = st.selectbox("수익률 모델", options=['정규분포 (Normal)', 'Fat-Tail (극단값 多)', '체제 전환 (Bull/Bear)', 'Bootstrap (과거 데이터)'], index=0, key="mc_model")

    if st.button("🚀 몬테카를로 시뮬레이션 실행", key="btn_monte"):
        with st.spinner(f"{mc_simulations:,}회 시뮬레이션 실행 중..."):
            if return_model == '정규분포 (Normal)':
                generator = NormalReturnGenerator(mc_annual_return, mc_volatility)
            elif return_model == 'Fat-Tail (극단값 多)':
                generator = FatTailReturnGenerator(mc_annual_return, mc_volatility, df=5)
            elif return_model == '체제 전환 (Bull/Bear)':
                generator = RegimeSwitchingGenerator()
            else:
                historical_returns = np.random.normal(0.10, 0.18, 50)
                generator = BootstrapReturnGenerator(historical_returns)
            
            config = SimulationConfig(mc_initial_assets, mc_annual_return, mc_volatility, mc_inflation, mc_withdrawal_rate, mc_years, mc_simulations)
            simulator = RetirementSimulator(config, generator)
            result = simulator.run()
            success_rate = result.success_rate
            
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            col_r1, col_r2, col_r3, col_r4 = st.columns(4)
            with col_r1:
                if success_rate >= 95: st.markdown(f'<div class="success-box"><h3>✅ {success_rate:.1f}%</h3>매우 안전</div>', unsafe_allow_html=True)
                elif success_rate >= 80: st.markdown(f'<div class="warning-box"><h3>⚠️ {success_rate:.1f}%</h3>보통</div>', unsafe_allow_html=True)
                else: st.markdown(f'<div class="danger-box"><h3>❌ {success_rate:.1f}%</h3>위험</div>', unsafe_allow_html=True)
            with col_r2: st.metric("성공/전체", f"{result.success_count:,}/{mc_simulations:,}")
            with col_r3: st.metric("평균 잔액", f"₩{result.statistics['mean_final']:,.0f}만원")
            with col_r4: st.metric("최악 잔액 (5%)", f"₩{result.statistics['percentile_5']:,.0f}만원")
            st.markdown('</div>', unsafe_allow_html=True)

            fig_mc = make_subplots(rows=2, cols=2, subplot_titles=('백분위수별 자산 추이', '최종 잔액 분포', '샘플 경로 (100개)', '연도별 고갈 확률'), vertical_spacing=0.12)
            years_array = np.arange(0, mc_years + 1)
            percentiles = [5, 25, 50, 75, 95]
            colors = ['#FF5252', '#FFA500', '#FFD700', '#00E676', '#00B8D4']
            
            for p, color in zip(percentiles, colors):
                p_values = np.percentile(result.paths, p, axis=0)
                fig_mc.add_trace(go.Scatter(x=years_array, y=p_values, mode='lines', name=f'{p}%ile', line=dict(color=color, width=2)), row=1, col=1)
            
            fig_mc.add_trace(go.Histogram(x=result.final_balances, nbinsx=50, name='분포', marker=dict(color='#29B6F6')), row=1, col=2)
            
            sample_indices = np.random.choice(mc_simulations, min(100, mc_simulations), replace=False)
            for idx in sample_indices:
                fig_mc.add_trace(go.Scatter(x=years_array, y=result.paths[idx, :], mode='lines', line=dict(color='rgba(255, 107, 107, 0.3)', width=0.5), showlegend=False, hoverinfo='skip'), row=2, col=1)
            
            depletion_probs = [np.sum(result.paths[:, year] == 0) / mc_simulations * 100 for year in range(mc_years + 1)]
            fig_mc.add_trace(go.Scatter(x=years_array, y=depletion_probs, mode='lines+markers', name='고갈 확률', line=dict(color='#FF5252', width=3)), row=2, col=2)
            
            fig_mc.update_layout(height=900, template="plotly_dark", showlegend=True, plot_bgcolor="#0E1117", paper_bgcolor="#0E1117")
            st.plotly_chart(fig_mc, use_container_width=True)

            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("⚡ 스트레스 테스트")
            crash_scenarios = [('2008 금융위기 (-40%)', -0.40), ('닷컴 버블 (-50%)', -0.50), ('1987 블랙먼데이 (-20%)', -0.20)]
            stress_results = StressTester.run_stress_test(config, crash_scenarios)
            stress_data = [{"시나리오": k, "성공률": f"{v['success_rate']:.1f}%", "평균 잔액": f"₩{v['mean_final']:,.0f}만원"} for k, v in stress_results.items()]
            st.dataframe(pd.DataFrame(stress_data).set_index("시나리오"), use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------
# [TAB 3] Sensitivity Analysis
# --------------------------------------------------------------------------------
with tab3:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.header("📊 민감도 분석")
    st.markdown('</div>', unsafe_allow_html=True)
    
    col_s1, col_s2 = st.columns(2)
    with col_s1:
        sa_initial_assets = st.number_input("초기 자산 (만원)", value=int(st.session_state.get('retirement_assets', 50000)), step=1000, key="sa_assets")
        sa_base_return = st.number_input("기준 수익률 (%)", value=7.0, step=0.1, key="sa_return")
        sa_volatility = st.number_input("변동성 (%)", value=12.0, step=0.5, key="sa_vol")
    with col_s2:
        sa_inflation = st.number_input("물가상승률 (%)", value=2.5, step=0.1, key="sa_inflation")
        sa_years = st.number_input("은퇴 기간 (년)", value=30, step=1, key="sa_years")
        sa_target_success = st.slider("목표 성공률 (%)", 80.0, 99.0, 95.0, 1.0, key="sa_target")
    
    if st.button("🔍 민감도 분석 실행", key="btn_sensitivity"):
        with st.spinner("다양한 시나리오 분석 중..."):
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("📈 인출률별 성공률")
            withdrawal_rates = np.arange(2.0, 6.1, 0.2)
            success_rates_by_wr = []
            
            for wr in withdrawal_rates:
                config = SimulationConfig(sa_initial_assets, sa_base_return, sa_volatility, sa_inflation, wr, sa_years, 2000)
                generator = NormalReturnGenerator(sa_base_return, sa_volatility)
                simulator = RetirementSimulator(config, generator)
                success_rates_by_wr.append(simulator.run().success_rate)
            
            fig_wr = go.Figure()
            fig_wr.add_trace(go.Scatter(x=withdrawal_rates, y=success_rates_by_wr, mode='lines+markers', name='성공률', line=dict(color='#00E676', width=3)))
            fig_wr.add_hline(y=sa_target_success, line_dash="dash", line_color="#FFA500", annotation_text=f"목표: {sa_target_success}%")
            fig_wr.update_layout(title="인출률 vs 성공률", xaxis_title="인출률 (%)", yaxis_title="성공률 (%)", template="plotly_dark", height=500)
            st.plotly_chart(fig_wr, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)
            
            st.markdown('<div class="metric-card">', unsafe_allow_html=True)
            st.subheader("🔥 인출률 × 수익률 히트맵")
            wr_range = np.arange(2.0, 6.5, 0.5)
            ret_range = np.arange(4.0, 10.5, 0.5)
            heatmap_data = np.zeros((len(ret_range), len(wr_range)))
            
            for i, ret in enumerate(ret_range):
                for j, wr in enumerate(wr_range):
                    config = SimulationConfig(sa_initial_assets, ret, sa_volatility, sa_inflation, wr, sa_years, 1000)
                    simulator = RetirementSimulator(config, NormalReturnGenerator(ret, sa_volatility))
                    heatmap_data[i, j] = simulator.run().success_rate
            
            fig_hm = go.Figure(data=go.Heatmap(z=heatmap_data, x=wr_range, y=ret_range, colorscale='RdYlGn', text=heatmap_data, texttemplate='%{text:.0f}%'))
            fig_hm.update_layout(title="성공률 히트맵 (인출률 × 수익률)", xaxis_title="인출률 (%)", yaxis_title="수익률 (%)", template="plotly_dark", height=600)
            st.plotly_chart(fig_hm, use_container_width=True)
            st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------
# [TAB 4] Strategy Backtest + Withdrawal Simulation
# --------------------------------------------------------------------------------
with tab4:
    st.markdown('<div class="metric-card">', unsafe_allow_html=True)
    st.subheader("🧪 전략 백테스팅")
    
    col_cfg1, col_cfg2 = st.columns([1, 1])
    
    with col_cfg1:
        st.markdown("**1️⃣ 포트폴리오 구성**")
        num_assets = st.slider("종목 개수", 1, 10, 3, key="bt_num")
        tickers = []
        weights = []
        num_cols = min(num_assets, 5)
        for idx in range(num_assets):
            if idx % num_cols == 0: cols = st.columns(num_cols)
            with cols[idx % num_cols]:
                default_t = ["SPY", "QQQ", "TLT", "GLD", "VTI"][idx] if idx < 5 else "SPY"
                t = st.text_input(f"종목 {idx+1}", value=default_t, key=f"bt_t_{idx}").upper()
                w = st.number_input(f"비중 {idx+1}(%)", value=100//num_assets, key=f"bt_w_{idx}")
                tickers.append(t)
                weights.append(w)
        weight_sum = sum(weights)
        if weight_sum == 100: st.success(f"✅ 비중 합계: {weight_sum}%")
        else: st.warning(f"⚠️ 비중 합계: {weight_sum}% (100% 맞춰주세요)")

    with col_cfg2:
        st.markdown("**2️⃣ 기간 및 투자금 설정**")
        col_date1, col_date2 = st.columns(2)
        with col_date1: start_date = st.date_input("시작일", value=date(2010, 1, 1), key="bt_start")
        with col_date2: end_date = st.date_input("종료일", value=date(2023, 12, 31), key="bt_end")
        
        if st.button("🔍 종목 상장일 확인하기", key="btn_check_listing"):
            st.markdown("---")
            with st.spinner("데이터 조회 중..."):
                found_any = False
                for t in tickers:
                    if t:
                        try:
                            hist = yf.Ticker(t).history(period="max")
                            if not hist.empty:
                                st.success(f"📌 **{t}**: {hist.index[0].strftime('%Y-%m-%d')} 부터 데이터 있음")
                                found_any = True
                            else: st.error(f"❌ **{t}**: 데이터 없음")
                        except: st.error(f"⚠️ **{t}**: 조회 실패")
                if not found_any and not tickers: st.warning("입력된 종목이 없습니다.")
            st.markdown("---")

        initial_cap = st.number_input("초기 투자금 (만원)", value=10000, step=100, key="bt_capital")

    st.markdown('</div>', unsafe_allow_html=True)

    if st.button("⚡ 백테스팅 실행", key="btn_backtest"):
        if weight_sum != 100: 
            st.error("❌ 비중 합계가 100%가 아닙니다.")
        else:
            with st.spinner("🚀 타임머신 가동 중..."):
                try:
                    data = yf.download(tickers, start=start_date, end=end_date, progress=False)
                    
                    if isinstance(data, pd.Series): 
                        df = data.to_frame(name=tickers[0])
                    elif 'Adj Close' in data.columns: 
                        df = data['Adj Close']
                    elif 'Close' in data.columns: 
                        df = data['Close']
                    else: 
                        df = data
                    
                    df = df.ffill().dropna()
                    
                    if df.empty: 
                        st.error(f"❌ 선택한 기간에 데이터가 없습니다.")
                    else:
                        if len(tickers) == 1:
                            if isinstance(df, pd.Series): 
                                df = df.to_frame(name=tickers[0])
                            if tickers[0] not in df.columns: 
                                df.columns = [tickers[0]]
                            norm = df / df.iloc[0]
                            port_val = norm[tickers[0]] * initial_cap
                        else:
                            norm = df / df.iloc[0]
                            w_df = pd.DataFrame()
                            for i, t in enumerate(tickers):
                                if t in norm.columns: 
                                    w_df[t] = norm[t] * (weights[i] / 100)
                            port_val = w_df.sum(axis=1) * initial_cap

                        # 세션에 저장 (AI 분석을 위해)
                        st.session_state['backtest_port_val'] = port_val
                        st.session_state['backtest_initial_cap'] = initial_cap
                        st.session_state['backtest_tickers'] = tickers
                        st.session_state['backtest_weights'] = weights
                        st.session_state['backtest_start_date'] = start_date
                        st.session_state['backtest_end_date'] = end_date

                        fig_bt = go.Figure()
                        fig_bt.add_trace(go.Scatter(
                            x=port_val.index, y=port_val, mode='lines', name='포트폴리오',
                            line=dict(color='#29B6F6', width=2), fill='tozeroy', fillcolor='rgba(41, 182, 246, 0.1)',
                            hovertemplate='<b>%{x|%Y-%m-%d}</b><br>평가액: ₩%{y:,.0f}만원<extra></extra>'
                        ))
                        fig_bt.add_hline(y=initial_cap, line_dash="dash", line_color="#4A5568", annotation_text=f"초기: {initial_cap:,}만원")
                        fig_bt.update_layout(
                            title={'text': f"백테스팅 결과 ({start_date} ~ {end_date})", 'x': 0.5, 'xanchor': 'center'}, 
                            template="plotly_dark", height=600, hovermode="x unified", 
                            xaxis=dict(title="날짜", rangeslider=dict(visible=True, thickness=0.05), type="date"), 
                            yaxis=dict(title="평가액 (만원)", tickformat=",", gridcolor="#2D3748"), 
                            plot_bgcolor="#0E1117", paper_bgcolor="#0E1117"
                        )
                        st.plotly_chart(fig_bt, use_container_width=True)

                        st.subheader("📊 성과 지표")
                        total_return = ((port_val.iloc[-1] / initial_cap) - 1) * 100
                        days = (port_val.index[-1] - port_val.index[0]).days
                        annual_return = (((port_val.iloc[-1] / initial_cap) ** (365 / days)) - 1) * 100 if days > 0 else 0
                        max_dd = ((port_val - port_val.cummax()) / port_val.cummax() * 100).min()
                        volatility = port_val.pct_change().dropna().std() * np.sqrt(252) * 100
                        
                        # 세션에 성과 지표 저장
                        st.session_state['backtest_metrics'] = {
                            'final_value': port_val.iloc[-1],
                            'total_return': total_return,
                            'cagr': annual_return,
                            'volatility': volatility,
                            'mdd': max_dd
                        }
                        
                        col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns(5)
                        with col_m1: st.metric("최종 평가액", f"₩{port_val.iloc[-1]:,.0f}만원")
                        with col_m2: st.metric("총 수익률", f"{total_return:+.2f}%")
                        with col_m3: st.metric("CAGR", f"{annual_return:.2f}%")
                        with col_m4: st.metric("MDD", f"{max_dd:.2f}%")
                        with col_m5: st.metric("변동성", f"{volatility:.2f}%")

                        st.subheader("📅 연도별 성과 분석")
                        yearly_val = port_val.resample('Y').last()
                        yearly_ret = yearly_val.pct_change().fillna(0) * 100
                        df_yearly_bt = pd.DataFrame({
                            "연도": yearly_val.index.year, 
                            "연말 평가액": yearly_val.values, 
                            "연 수익률": yearly_ret.values
                        })
                        df_yearly_bt['누적 수익률'] = ((df_yearly_bt['연말 평가액'] / initial_cap) - 1) * 100
                        
                        df_bt_show = pd.DataFrame()
                        df_bt_show['연도'] = df_yearly_bt['연도'].astype(str)
                        df_bt_show['연말 평가액 (만원)'] = df_yearly_bt['연말 평가액'].apply(lambda x: f"{x:,.0f}")
                        df_bt_show['연 수익률 (%)'] = df_yearly_bt['연 수익률'].apply(lambda x: f"{x:+.2f}%")
                        df_bt_show['누적 수익률 (%)'] = df_yearly_bt['누적 수익률'].apply(lambda x: f"{x:+.2f}%")
                        st.dataframe(df_bt_show.set_index("연도"), use_container_width=True)

                except Exception as e:
                    st.error(f"❌ 오류 발생: {str(e)}")

    # 인출 백테스팅 (기존 코드 유지)
    if 'backtest_port_val' in st.session_state:
        st.markdown("---")
        st.markdown('<div class="withdrawal-section">', unsafe_allow_html=True)
        st.header("💰 은퇴 포트폴리오 인출 백테스팅")
        st.caption("과거 데이터 기반 인출 시뮬레이션")
        
        col_wr1, col_wr2, col_wr3 = st.columns(3)
        with col_wr1:
            withdrawal_rate_bt = st.slider("연간 인출률 (%)", 2.0, 8.0, 4.0, 0.1, format="%.1f%%", key="bt_withdrawal_rate")
        with col_wr2:
            withdrawal_freq = st.selectbox("인출 주기", options=["월간", "연간"], index=0, key="bt_withdrawal_freq")
        with col_wr3:
            apply_inflation_bt = st.checkbox("✅ 인플레이션 조정", value=True, key="bt_apply_inflation")
        
        if apply_inflation_bt:
            inflation_rate_bt = st.slider("물가상승률 (%)", 0.0, 5.0, 2.5, 0.1, format="%.1f%%", key="bt_inflation_rate")
        else:
            inflation_rate_bt = 0.0
        
        initial_cap_wd = st.session_state['backtest_initial_cap']
        annual_withdrawal_bt = initial_cap_wd * (withdrawal_rate_bt / 100)
        monthly_withdrawal_bt = annual_withdrawal_bt / 12
        
        st.info(f"**💰 인출 설정** | 연간: {annual_withdrawal_bt:,.0f}만원 | 월간: {monthly_withdrawal_bt:,.0f}만원")
        
        if st.button("🚀 인출 백테스팅 실행", key="btn_withdrawal_backtest"):
            with st.spinner("인출 시뮬레이션 실행 중..."):
                try:
                    port_val = st.session_state['backtest_port_val'].copy()
                    
                    balance_history = []
                    withdrawal_history = []
                    cumulative_withdrawals = []
                    dates_history = []
                    
                    current_balance = initial_cap_wd
                    current_withdrawal = monthly_withdrawal_bt if withdrawal_freq == "월간" else annual_withdrawal_bt
                    cumulative_withdrawal = 0
                    
                    normalized_returns = port_val / port_val.iloc[0]
                    
                    if withdrawal_freq == "월간":
                        monthly_returns = normalized_returns.resample('M').last().ffill()
                        
                        for idx in range(len(monthly_returns)):
                            date_idx = monthly_returns.index[idx]
                            market_multiplier = monthly_returns.iloc[idx]
                            
                            if idx == 0:
                                current_balance = initial_cap_wd
                            else:
                                prev_multiplier = monthly_returns.iloc[idx-1]
                                period_return = (market_multiplier / prev_multiplier) - 1
                                current_balance = current_balance * (1 + period_return)
                            
                            current_balance -= current_withdrawal
                            cumulative_withdrawal += current_withdrawal
                            
                            balance_history.append(max(current_balance, 0))
                            withdrawal_history.append(current_withdrawal)
                            cumulative_withdrawals.append(cumulative_withdrawal)
                            dates_history.append(date_idx)
                            
                            if apply_inflation_bt and (idx + 1) % 12 == 0:
                                current_withdrawal *= (1 + inflation_rate_bt / 100)
                            
                            if current_balance <= 0:
                                current_balance = 0
                                for remaining_idx in range(idx + 1, len(monthly_returns)):
                                    balance_history.append(0)
                                    withdrawal_history.append(0)
                                    cumulative_withdrawals.append(cumulative_withdrawal)
                                    dates_history.append(monthly_returns.index[remaining_idx])
                                break
                    
                    else:
                        yearly_returns = normalized_returns.resample('Y').last().ffill()
                        
                        for idx in range(len(yearly_returns)):
                            date_idx = yearly_returns.index[idx]
                            market_multiplier = yearly_returns.iloc[idx]
                            
                            if idx == 0:
                                current_balance = initial_cap_wd
                            else:
                                prev_multiplier = yearly_returns.iloc[idx-1]
                                period_return = (market_multiplier / prev_multiplier) - 1
                                current_balance = current_balance * (1 + period_return)
                            
                            current_balance -= current_withdrawal
                            cumulative_withdrawal += current_withdrawal
                            
                            balance_history.append(max(current_balance, 0))
                            withdrawal_history.append(current_withdrawal)
                            cumulative_withdrawals.append(cumulative_withdrawal)
                            dates_history.append(date_idx)
                            
                            if apply_inflation_bt:
                                current_withdrawal *= (1 + inflation_rate_bt / 100)
                            
                            if current_balance <= 0:
                                current_balance = 0
                                for remaining_idx in range(idx + 1, len(yearly_returns)):
                                    balance_history.append(0)
                                    withdrawal_history.append(0)
                                    cumulative_withdrawals.append(cumulative_withdrawal)
                                    dates_history.append(yearly_returns.index[remaining_idx])
                                break
                    
                    fig_withdrawal = make_subplots(
                        rows=2, cols=1,
                        subplot_titles=('자산 추이 (인출 고려)', '누적 인출액 추이'),
                        vertical_spacing=0.15,
                        row_heights=[0.6, 0.4]
                    )
                    
                    fig_withdrawal.add_trace(go.Scatter(
                        x=dates_history, y=balance_history, mode='lines', name='잔여 자산',
                        line=dict(color='#00E676', width=3), fill='tozeroy', fillcolor='rgba(0, 230, 118, 0.1)',
                        hovertemplate='<b>%{x|%Y-%m-%d}</b><br>잔여 자산: ₩%{y:,.0f}만원<extra></extra>'
                    ), row=1, col=1)
                    
                    fig_withdrawal.add_hline(y=0, line_dash="solid", line_color="#FF5252", annotation_text="고갈선", row=1, col=1)
                    
                    fig_withdrawal.add_trace(go.Scatter(
                        x=dates_history, y=cumulative_withdrawals, mode='lines', name='누적 인출액',
                        line=dict(color='#FFA500', width=2), fill='tozeroy', fillcolor='rgba(255, 165, 0, 0.1)',
                        hovertemplate='<b>%{x|%Y-%m-%d}</b><br>누적 인출: ₩%{y:,.0f}만원<extra></extra>'
                    ), row=2, col=1)
                    
                    fig_withdrawal.update_layout(
                        title={'text': "은퇴 포트폴리오 인출 백테스팅", 'x': 0.5, 'xanchor': 'center'},
                        template="plotly_dark", height=900, hovermode="x unified",
                        plot_bgcolor="#0E1117", paper_bgcolor="#0E1117", showlegend=True
                    )
                    
                    fig_withdrawal.update_xaxes(title_text="날짜", row=2, col=1)
                    fig_withdrawal.update_yaxes(title_text="금액 (만원)", tickformat=",", row=1, col=1)
                    fig_withdrawal.update_yaxes(title_text="금액 (만원)", tickformat=",", row=2, col=1)
                    
                    st.plotly_chart(fig_withdrawal, use_container_width=True)
                    
                    st.subheader("📊 인출 백테스팅 성과 지표")
                    
                    final_balance_wd = balance_history[-1]
                    total_withdrawn = cumulative_withdrawals[-1]
                    years_lasted = len(balance_history) / (12 if withdrawal_freq == "월간" else 1)
                    survival_rate = (final_balance_wd / initial_cap_wd) * 100 if initial_cap_wd > 0 else 0
                    
                    col_wd1, col_wd2, col_wd3, col_wd4, col_wd5 = st.columns(5)
                    
                    with col_wd1:
                        st.metric("최종 잔액", f"₩{final_balance_wd:,.0f}만원", delta=f"{survival_rate:+.1f}% vs 초기")
                    with col_wd2:
                        st.metric("총 인출액", f"₩{total_withdrawn:,.0f}만원")
                    with col_wd3:
                        st.metric("지속 기간", f"{years_lasted:.1f}년")
                    with col_wd4:
                        avg_annual_withdrawal = total_withdrawn / max(years_lasted, 1)
                        st.metric("연평균 인출액", f"₩{avg_annual_withdrawal:,.0f}만원")
                    with col_wd5:
                        if final_balance_wd > initial_cap_wd * 0.5:
                            st.success("✅ 자산 유지")
                        elif final_balance_wd > 0:
                            st.warning("⚠️ 주의 필요")
                        else:
                            st.error("❌ 자산 고갈")
                    
                    st.subheader("📅 연도별 인출 상세 분석")
                    
                    df_withdrawal = pd.DataFrame({
                        '날짜': dates_history, '잔여자산': balance_history,
                        '인출액': withdrawal_history, '누적인출': cumulative_withdrawals
                    })
                    
                    df_withdrawal['연도'] = pd.to_datetime(df_withdrawal['날짜']).dt.year
                    df_yearly_withdrawal = df_withdrawal.groupby('연도').agg({
                        '잔여자산': 'last', '인출액': 'sum', '누적인출': 'last'
                    }).reset_index()
                    
                    df_yearly_withdrawal['연초자산'] = [initial_cap_wd] + df_yearly_withdrawal['잔여자산'].iloc[:-1].tolist()
                    df_yearly_withdrawal['수익금'] = (
                        df_yearly_withdrawal['잔여자산'] - df_yearly_withdrawal['연초자산'] + df_yearly_withdrawal['인출액']
                    )
                    df_yearly_withdrawal['연수익률'] = np.where(
                        df_yearly_withdrawal['연초자산'] > 0,
                        (df_yearly_withdrawal['수익금'] / df_yearly_withdrawal['연초자산']) * 100, 0
                    )
                    df_yearly_withdrawal['누적수익률'] = np.where(
                        initial_cap_wd > 0,
                        ((df_yearly_withdrawal['잔여자산'] + df_yearly_withdrawal['누적인출'] - initial_cap_wd) / initial_cap_wd) * 100, 0
                    )
                    
                    df_show_withdrawal = pd.DataFrame()
                    df_show_withdrawal['연도'] = df_yearly_withdrawal['연도'].astype(str)
                    df_show_withdrawal['연초 자산'] = df_yearly_withdrawal['연초자산'].apply(lambda x: f"{x:,.0f}")
                    df_show_withdrawal['수익금'] = df_yearly_withdrawal['수익금'].apply(lambda x: f"{x:+,.0f}")
                    df_show_withdrawal['인출액'] = df_yearly_withdrawal['인출액'].apply(lambda x: f"{x:,.0f}")
                    df_show_withdrawal['연말 잔액'] = df_yearly_withdrawal['잔여자산'].apply(lambda x: f"{x:,.0f}")
                    df_show_withdrawal['연 수익률'] = df_yearly_withdrawal['연수익률'].apply(lambda x: f"{x:+.2f}%")
                    df_show_withdrawal['누적 수익률'] = df_yearly_withdrawal['누적수익률'].apply(lambda x: f"{x:+.2f}%")
                    df_show_withdrawal['누적 인출'] = df_yearly_withdrawal['누적인출'].apply(lambda x: f"{x:,.0f}")
                    
                    st.dataframe(df_show_withdrawal.set_index("연도"), use_container_width=True, height=400)
                    
                    st.markdown("---")
                    st.subheader("💡 백테스팅 인사이트")
                    
                    col_insight1, col_insight2 = st.columns(2)
                    
                    with col_insight1:
                        if final_balance_wd > 0:
                            st.markdown(f"""
                            <div class="success-box">
                            <h4>✅ 포트폴리오 생존 성공</h4>
                            <p>• 최종 잔액: {final_balance_wd:,.0f}만원 ({survival_rate:+.1f}%)</p>
                            <p>• 총 {years_lasted:.1f}년간 {total_withdrawn:,.0f}만원 인출</p>
                            </div>
                            """, unsafe_allow_html=True)
                        else:
                            depletion_data = df_yearly_withdrawal[df_yearly_withdrawal['잔여자산'] <= 0]
                            depletion_year = depletion_data.iloc[0]['연도'] if len(depletion_data) > 0 else "N/A"
                            st.markdown(f"""
                            <div class="danger-box">
                            <h4>⚠️ 자산 고갈 발생</h4>
                            <p>• 고갈 시점: {depletion_year}년</p>
                            <p>• 지속 기간: {years_lasted:.1f}년</p>
                            </div>
                            """, unsafe_allow_html=True)
                    
                    with col_insight2:
                        avg_return = df_yearly_withdrawal['연수익률'].mean()
                        best_year = df_yearly_withdrawal.loc[df_yearly_withdrawal['연수익률'].idxmax()]
                        worst_year = df_yearly_withdrawal.loc[df_yearly_withdrawal['연수익률'].idxmin()]
                        
                        st.markdown(f"""
                        <div class="warning-box">
                        <h4>📈 수익률 분석</h4>
                        <p>• 평균: {avg_return:+.2f}%</p>
                        <p>• 최고: {int(best_year['연도'])}년 ({best_year['연수익률']:+.2f}%)</p>
                        <p>• 최저: {int(worst_year['연도'])}년 ({worst_year['연수익률']:+.2f}%)</p>
                        </div>
                        """, unsafe_allow_html=True)
                
                except Exception as e:
                    st.error(f"❌ 오류: {str(e)}")
        
        st.markdown('</div>', unsafe_allow_html=True)

# --------------------------------------------------------------------------------
# [TAB 5] AI Portfolio Analysis
# --------------------------------------------------------------------------------
with tab5:
    st.header("🤖 AI 포트폴리오 분석")
    st.caption("Gemini AI를 활용한 전문 애널리스트 수준의 포트폴리오 및 종목 분석")
    
    # API 키 확인
    if 'gemini_api_key' not in st.session_state or not st.session_state['gemini_api_key']:
        st.warning("⚠️ 좌측 사이드바에서 Gemini API 키를 입력해주세요.")
        st.info("""
        **Gemini API 키 발급 방법:**
        1. [Google AI Studio](https://makersuite.google.com/app/apikey) 접속
        2. 'Get API Key' 클릭
        3. 발급받은 키를 사이드바에 입력
        """)
    else:
        # 백테스팅 데이터 확인
        if 'backtest_tickers' not in st.session_state:
            st.info("💡 먼저 **전략 백테스팅** 탭에서 포트폴리오 백테스팅을 실행해주세요.")
        else:
            # Gemini 모델 초기화
            api_key = st.session_state['gemini_api_key']
            
            # 모델 설정 (Flash 모델 우선 사용)
            model = True  # 자동 복구 모드를 위해 초기화는 함수 내부에서 처리
            
            if model:
                tickers = st.session_state['backtest_tickers']
                weights = st.session_state['backtest_weights']
                
                st.markdown('<div class="metric-card">', unsafe_allow_html=True)
                st.subheader("📋 현재 포트폴리오")
                
                portfolio_summary_cols = st.columns(len(tickers))
                for idx, (ticker, weight) in enumerate(zip(tickers, weights)):
                    with portfolio_summary_cols[idx]:
                        st.metric(f"{ticker}", f"{weight}%")
                
                st.markdown('</div>', unsafe_allow_html=True)
                
                # 분석 유형 선택
                analysis_type = st.radio(
                    "분석 유형 선택",
                    options=["포트폴리오 종합 분석", "개별 종목 분석"],
                    horizontal=True
                )
                
                if analysis_type == "포트폴리오 종합 분석":
                    st.markdown('<div class="ai-analysis-box">', unsafe_allow_html=True)
                    st.subheader("🎯 포트폴리오 종합 분석")
                    
                    if st.button("🚀 AI 분석 시작", key="btn_portfolio_analysis", type="primary"):
                        with st.spinner("🤖 Gemini AI가 포트폴리오를 분석하고 있습니다... (30-60초 소요)"):
                            # 개별 종목 데이터 수집
                            individual_stocks = []
                            progress_bar = st.progress(0)
                            
                            for idx, (ticker, weight) in enumerate(zip(tickers, weights)):
                                fundamentals = get_stock_fundamentals(ticker)
                                if fundamentals:
                                    fundamentals['weight'] = weight
                                    individual_stocks.append(fundamentals)
                                progress_bar.progress((idx + 1) / len(tickers))
                            
                            progress_bar.empty()
                            
                            # 포트폴리오 데이터 준비
                            portfolio_data = {
                                'initial_capital': st.session_state.get('backtest_initial_cap', 0),
                                'start_date': st.session_state.get('backtest_start_date', 'N/A'),
                                'end_date': st.session_state.get('backtest_end_date', 'N/A'),
                                'final_value': st.session_state.get('backtest_metrics', {}).get('final_value', 0),
                                'total_return': st.session_state.get('backtest_metrics', {}).get('total_return', 0),
                                'cagr': st.session_state.get('backtest_metrics', {}).get('cagr', 0),
                                'volatility': st.session_state.get('backtest_metrics', {}).get('volatility', 0),
                                'mdd': st.session_state.get('backtest_metrics', {}).get('mdd', 0)
                            }
                            
                            # AI 분석 실행
                            analysis_result = analyze_portfolio_with_gemini(api_key, portfolio_data, individual_stocks)
                            
                            st.markdown("### 📊 AI 분석 결과")
                            st.markdown(analysis_result)
                            
                            # 다운로드 버튼
                            st.download_button(
                                label="📥 분석 결과 다운로드",
                                data=analysis_result,
                                file_name=f"portfolio_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                mime="text/plain"
                            )
                    
                    st.markdown('</div>', unsafe_allow_html=True)
                
                else:  # 개별 종목 분석
                    st.markdown('<div class="ai-analysis-box">', unsafe_allow_html=True)
                    st.subheader("🔍 개별 종목 분석")
                    
                    selected_ticker = st.selectbox(
                        "분석할 종목 선택",
                        options=tickers,
                        key="selected_stock"
                    )
                    
                    if st.button("🚀 AI 분석 시작", key="btn_stock_analysis", type="primary"):
                        with st.spinner(f"🤖 {selected_ticker} 종목을 심층 분석하고 있습니다... (20-40초 소요)"):
                            # 종목 데이터 수집
                            stock_data = get_stock_fundamentals(selected_ticker)
                            
                            if stock_data:
                                # 종목 정보 카드
                                st.markdown('<div class="stock-card">', unsafe_allow_html=True)
                                st.markdown(f"### [{stock_data['ticker']}] {stock_data['name']}")
                                
                                col1, col2, col3, col4 = st.columns(4)
                                with col1:
                                    st.metric("현재 가격", f"${stock_data['current_price']:.2f}")
                                with col2:
                                    st.metric("시가총액", f"${stock_data['market_cap']/1e9:.1f}B")
                                with col3:
                                    st.metric("PER", f"{stock_data['pe_ratio']:.2f}")
                                with col4:
                                    st.metric("1년 수익률", f"{stock_data['year_return']:+.2f}%")
                                
                                st.markdown('</div>', unsafe_allow_html=True)
                                
                                # AI 분석 실행
                                analysis_result = analyze_individual_stock_with_gemini(api_key, stock_data)
                                
                                st.markdown("### 📊 AI 분석 결과")
                                st.markdown(analysis_result)
                                
                                # 다운로드 버튼
                                st.download_button(
                                    label="📥 분석 결과 다운로드",
                                    data=analysis_result,
                                    file_name=f"{selected_ticker}_analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt",
                                    mime="text/plain"
                                )
                            else:
                                st.error(f"❌ {selected_ticker} 데이터를 가져올 수 없습니다.")
                    
                    st.markdown('</div>', unsafe_allow_html=True)

# Footer
st.markdown("---")
st.caption("🔥 FIRE UNIVERSE V3 Professional Edition | 금융공학 기반 은퇴 시뮬레이션 엔진 + AI 분석")