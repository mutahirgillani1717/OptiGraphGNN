import torch
import torch.nn.functional as F
from torch_geometric.nn import GCNConv

class OptiGraphNet(torch.nn.Module):
    def __init__(self, num_node_features, num_classes):
        super(OptiGraphNet, self).__init__()
        # Two layers of Graph Convolutions
        self.conv1 = GCNConv(num_node_features, 16)
        self.conv2 = GCNConv(16, num_classes)

    def forward(self, data):
        x, edge_index = data.x, data.edge_index

        # First convolution with ReLU activation
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, training=self.training)
        
        # Final convolution to output classes (Fraud vs. Legitimate)
        x = self.conv2(x, edge_index)

        return F.log_softmax(x, dim=1)