
import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from scipy.stats import norm

st.set_page_config(page_title="DSS Restock Tokopedia", page_icon="🛒", layout="wide")

st.markdown("""
<style>
.stApp{background:#f7faf7;}
[data-testid="stSidebar"]{background:linear-gradient(180deg,#03AC0E,#008F3D);}
.header{background:linear-gradient(90deg,#03AC0E,#42B549);padding:18px;border-radius:18px;color:white;}
.kpi{background:white;padding:12px;border-radius:14px;box-shadow:0 3px 12px rgba(0,0,0,.08);}
</style>
""", unsafe_allow_html=True)

@st.cache_data
def load():
    df=pd.read_csv("produk_tokopedia.csv")
    df=df.rename(columns={
        "Nama Produk":"product_name","Nama Toko":"store_name","Lokasi Toko":"city",
        "Terjual":"sold","Jumlah Ulasan":"review_count","Rating":"rating",
        "Harga (IDR)":"price","Diskon (%)":"discount"
    })
    def sold(x):
        s=str(x).lower()
        if "rb" in s:
            try:return int(float(s.split("rb")[0].replace("+",""))*1000)
            except:return 0
        n=''.join(c for c in s if c.isdigit())
        return int(n) if n else 0
    df["sold"]=df["sold"].apply(sold)
    for c in ["rating","price","discount"]:
        df[c]=pd.to_numeric(df[c],errors="coerce")
    df["review_count"]=pd.to_numeric(df["review_count"].astype(str).str.extract(r'(\d+)')[0],errors="coerce")
    return df.fillna(0)

df=load()

st.markdown("""<div class='header'>
<h1>🛒 DSS OPTIMASI RESTOCK PRODUK TOKOPEDIA</h1>
<h4>Decision Under Certainty • Risk • Uncertainty • Probabilistic Modeling • Utility • Simulation</h4>
<p><b>Disusun Oleh : Ferdyanto Abangan</b></p>
</div>""", unsafe_allow_html=True)

st.sidebar.title("🛒 TOKOPEDIA DSS")
risk=st.sidebar.selectbox("Preferensi Risiko",["Conservative","Moderate","Aggressive"])

sc=MinMaxScaler()
df["certainty_score"]=(sc.fit_transform(df[["sold","rating","review_count"]])@[0.5,0.3,0.2])
df["ev_score"]=df["sold"]*1.1
df["uncertainty_score"]=((df["sold"]*1.2)+df["sold"]+(df["sold"]*0.7))/3

thr=df["sold"].quantile(.75)
df["target"]=(df["sold"]>=thr).astype(int)

X=df[["rating","review_count","price","discount"]]
y=df["target"]
Xtr,Xts,ytr,yts=train_test_split(X,y,test_size=.2,random_state=42)

lr=LogisticRegression(max_iter=1000)
lr.fit(Xtr,ytr)
df["probability_high_demand"]=lr.predict_proba(X)[:,1]

if risk=="Conservative":
    df["utility_score"]=np.sqrt(df["probability_high_demand"])
elif risk=="Moderate":
    df["utility_score"]=df["probability_high_demand"]
else:
    df["utility_score"]=df["probability_high_demand"]**2

mu=max(df.sold.mean(),1)
sigma=max(df.sold.std(),1)
df["simulation_score"]=norm.cdf(df["sold"],mu,sigma)

def normc(c):
    return MinMaxScaler().fit_transform(df[[c]])[:,0]

df["final_score"]=(
normc("certainty_score")*.15+
normc("ev_score")*.20+
normc("uncertainty_score")*.15+
normc("probability_high_demand")*.20+
normc("utility_score")*.15+
normc("simulation_score")*.15)

rank=df.sort_values("final_score",ascending=False)

a,b,c,d,e=st.columns(5)
a.metric("Produk",f"{len(df):,}")
b.metric("Toko",df["store_name"].nunique())
c.metric("Total Sold",f"{int(df['sold'].sum()):,}")
d.metric("Rating",round(df["rating"].mean(),2))
e.metric("Top DSS",round(rank.iloc[0]["final_score"],3))

tab1,tab2,tab3,tab4=st.tabs(["📊 Dashboard","🧠 DSS Analysis","📈 Simulation","🏆 Recommendation"])

with tab1:
    l,r=st.columns([2,1])
    with l:
        fig=px.bar(rank.head(15),x="final_score",y="product_name",orientation="h",
                   color="final_score",color_continuous_scale="greens",
                   title="Top 15 Produk Prioritas Restock")
        st.plotly_chart(fig,use_container_width=True)
    with r:
        p=pd.cut(rank.final_score,[0,.4,.7,1],labels=["Rendah","Sedang","Tinggi"]).value_counts()
        st.plotly_chart(px.pie(values=p.values,names=p.index,hole=.65,title="Distribusi Prioritas"),
                        use_container_width=True)

with tab2:
    c1,c2,c3=st.columns(3)
    c1.subheader("Certainty"); c1.dataframe(rank[["product_name","certainty_score"]].head(10))
    c2.subheader("Risk (EV)"); c2.dataframe(rank[["product_name","ev_score"]].head(10))
    c3.subheader("Uncertainty"); c3.dataframe(rank[["product_name","uncertainty_score"]].head(10))

    top=rank.iloc[0]
    radar=go.Figure(go.Scatterpolar(
        r=[top["certainty_score"],top["ev_score"],top["probability_high_demand"],top["utility_score"],top["simulation_score"]],
        theta=["Certainty","Risk","Probability","Utility","Simulation"],
        fill="toself"))
    st.plotly_chart(radar,use_container_width=True)

with tab3:
    sim=np.random.normal(mu,sigma,3000)
    st.plotly_chart(px.histogram(sim,nbins=60,title="Monte Carlo Simulation"),use_container_width=True)
    x,y,z=st.columns(3)
    x.metric("Expected Demand",int(sim.mean()))
    y.metric("Best Case",int(np.percentile(sim,95)))
    z.metric("Worst Case",int(np.percentile(sim,5)))

with tab4:
    best=rank.iloc[0]
    st.success(f"🏆 PRODUK TERBAIK UNTUK RESTOCK : {best['product_name']}")
    st.write(f"**Toko:** {best['store_name']}")
    st.write(f"**DSS Score:** {best['final_score']:.4f}")
    st.write(f"**Probabilitas High Demand:** {best['probability_high_demand']:.2%}")
    st.dataframe(rank.head(20)[["product_name","store_name","sold","final_score"]])

st.markdown("---")
st.markdown("### 👨‍🎓 Disusun Oleh : Ferdyanto Abangan")
