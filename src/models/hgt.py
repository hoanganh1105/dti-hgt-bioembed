import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from torch_geometric.nn import HGTConv, Linear

from dummy_data import build_dummy_heterodata

class HGT(torch.nn.Module):
    def __init__(self, data: HeteroData, hidden_channels=64, out_channels=2,
                 num_heads=2, num_layers=3):
        super().__init__()

        self.lin_dict = torch.nn.ModuleDict()
        for node_type in data.node_types:
            self.lin_dict[node_type] = Linear(-1, hidden_channels)

        self.convs = torch.nn.ModuleList()
        for _ in range(num_layers):
            conv = HGTConv(
                hidden_channels,
                hidden_channels,
                data.metadata(),
                heads=num_heads,
            )
            self.convs.append(conv)

        self.lin_out = Linear(hidden_channels, out_channels)

    def forward(self, x_dict, edge_index_dict):
        x_dict = {
            node_type: self.lin_dict[node_type](x).relu_()
            for node_type, x in x_dict.items()
        }

        for conv in self.convs:
            x_dict = conv(x_dict, edge_index_dict)

        # Classify drug effectiveness
        return self.lin_out(x_dict["drug"])

def evaluate(model, data, mask_name: str):
    model.eval()
    with torch.no_grad():
        out = model(data.x_dict, data.edge_index_dict)
        mask = data["drug"][mask_name]
        pred = out[mask].argmax(dim=-1)
        acc = (pred == data["drug"].y[mask]).float().mean().item()
    return acc

def train():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data = build_dummy_heterodata().to(device)
    model = HGT(data, hidden_channels=64, out_channels=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    with torch.no_grad():
        model(data.x_dict, data.edge_index_dict)

    train_mask = data["drug"].train_mask

    for epoch in range(1, 400):
        model.train()
        optimizer.zero_grad()
        out = model(data.x_dict, data.edge_index_dict)
        loss = F.cross_entropy(out[train_mask], data["drug"].y[train_mask])
        loss.backward()
        optimizer.step()

        if epoch % 10 == 0 or epoch == 1:
            train_acc = evaluate(model, data, "train_mask")
            val_acc = evaluate(model, data, "val_mask")
            print(f"Epoch {epoch:03d} | Loss: {loss.item():.4f} "
                  f"| Train Acc: {train_acc:.4f} | Val Acc: {val_acc:.4f}")

    test_acc = evaluate(model, data, "test_mask")
    print(f"\nTest Acc : {test_acc:.4f}")

if __name__ == "__main__":
    train()
