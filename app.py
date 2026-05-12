import streamlit as st
import torch
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
from torch_geometric.data import Data
from model import OptiGraphNet

# --- PAGE CONFIG ---
st.set_page_config(page_title="OptiGraph Forensic Engine", page_icon="🕸️", layout="wide")

st.markdown("""
    <style>
    .stApp { background-color: #0d1117; color: #58a6ff; }
    .stButton>button { background-color: #238636; color: white; border: none; width: 100%; }
    .metric-card { background-color: #161b22; padding: 15px; border-radius: 10px; border: 1px solid #30363d; }
    </style>
    """, unsafe_allow_html=True)

st.title("🕸️ OptiGraph: Forensic GNN Intelligence")
st.write("Analyze relational transaction networks to identify hidden fraud rings and mule accounts.")

# --- SIDEBAR: DATA INGESTION ---
with st.sidebar:
    st.header("📁 Data Ingestion")
    upload_file = st.file_uploader("Upload Transaction CSV", type=['csv'])
    
    st.write("---")
    st.header("⚙️ Analysis Settings")
    risk_threshold = st.slider("Risk Sensitivity", 0.0, 1.0, 0.5)

# --- MAIN LOGIC ---
if upload_file is not None:
    # 1. Load User Data
    df = pd.read_csv(upload_file)
    st.write("### 📜 Previewing Uploaded Transactions")
    st.dataframe(df.head())

    # Expecting columns: 'sender', 'receiver', 'amount'
    if all(col in df.columns for col in ['sender', 'receiver', 'amount']):
        
        # 2. Map Entities to Nodes
        all_nodes = list(set(df['sender']).union(set(df['receiver'])))
        node_map = {node: i for i, node in enumerate(all_nodes)}
        
        # 3. Create Edges
        edge_list = [[node_map[s], node_map[r]] for s, r in zip(df['sender'], df['receiver'])]
        edge_index = torch.tensor(edge_list).t().contiguous()

        # 4. Feature Engineering (Simplified for demo)
        # We use the 'amount' as a node feature based on total sent
        node_features = []
        for node in all_nodes:
            total_sent = df[df['sender'] == node]['amount'].sum()
            node_features.append([total_sent])
        
        x = torch.tensor(node_features, dtype=torch.float)

        # 5. Run GNN Inference
        model = OptiGraphNet(num_node_features=1, num_classes=2)
        model.eval()
        with torch.no_grad():
            out = model(Data(x=x, edge_index=edge_index))
            preds = out.argmax(dim=1).numpy()

        # 6. Visualization
        col1, col2 = st.columns([2, 1])
        
        with col1:
            st.write("### 🗺️ Network Topology Analysis")
            G = nx.from_pandas_edgelist(df, 'sender', 'receiver')
            pos = nx.spring_layout(G)
            
            fig, ax = plt.subplots(figsize=(10, 7))
            fig.patch.set_facecolor('#0d1117')
            
            # Highlight Fraud Rings in Red
            colors = ['#f85149' if preds[node_map[node]] == 1 else '#58a6ff' for node in G.nodes()]
            
            nx.draw(G, pos, node_color=colors, with_labels=True, 
                    font_color='white', font_size=8, node_size=500, edge_color='#30363d')
            st.pyplot(fig)

        with col2:
            st.write("### 🚨 Forensic Report")
            flagged_accounts = [node for node in G.nodes() if preds[node_map[node]] == 1]
            
            st.error(f"Flagged {len(flagged_accounts)} Suspicious Accounts")
            for acc in flagged_accounts:
                st.write(f"⚠️ Account ID: `{acc}`")
            
            st.write("---")
            st.info("Analysis based on Message Passing logic: Accounts are flagged if they belong to a tightly knit cluster with abnormal flow volumes.")

    else:
        st.warning("Please ensure your CSV has 'sender', 'receiver', and 'amount' columns.")

else:
    st.info("Waiting for transaction data. Please upload a CSV to begin forensic analysis.")