🕸️ OptiGraph GNN: Forensic Fraud Intelligence
OptiGraph is a relational intelligence engine built with PyTorch Geometric. It utilizes Graph Convolutional Networks (GCNs) to identify coordinated fraud rings and financial mule accounts that traditional, tabular-based Machine Learning models often miss.

🏗️ Architectural Overview
Unlike standard AI that treats every transaction as an isolated event, OptiGraph analyzes the topology of the entire network:

Message Passing: Each node (account) aggregates features from its neighbors, allowing the AI to "sense" the risk of the surrounding neighborhood.

Graph Convolutions: Implements GCNConv layers to learn structural patterns like "Star Topologies" (mules) and "Chain Topologies" (money laundering sequences).

Forensic GUI: A Streamlit-based dashboard allowing users to upload custom transaction CSVs and visualize the network risk in real-time.

🚀 Key Features
Custom Data Ingestion: Upload any CSV with sender, receiver, and amount columns to begin analysis.

Relational Detection: Flags accounts not just based on their individual balance, but based on their connection to suspicious clusters.

Topology Visualization: Real-time graph rendering using NetworkX to map out financial relationships.

Interactive Risk Analysis: Dynamically adjust risk sensitivity to identify hidden nodes within complex transaction layers.

🔧 Installation & Usage
Clone the repository:
git clone https://github.com/mutahirgillani1717/OptiGraphGNN.git
cd OptiGraphGNN

Install requirements:
pip install torch torch-geometric networkx matplotlib streamlit pandas

Launch the Engine:
streamlit run app.py

📂 Sample CSV Structure
To test the forensic engine, use a CSV formatted as follows:

sender,receiver,amount
Acc_101,Acc_Mule_1,500
Acc_102,Acc_Mule_1,450
Acc_Mule_1,Acc_Withdrawal,950

Author: Syed Mutahir Hussain

Academic Context: Final Year Computer Science | UET Taxila

Domain: Graph Neural Networks (GNNs), Financial Forensic AI, & Relational Data Science