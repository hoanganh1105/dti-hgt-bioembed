import torch
import torch.nn.functional as F
from torch_geometric.data import HeteroData

def build_dummy_heterodata() -> HeteroData:
    """
    Giả lập một đồ thị dị thể (heterogeneous graph) gồm 3 loại node:
        - "drug"    : 200 node, vector đặc trưng 128 chiều (giả lập fingerprint)
        - "protein" : 150 node, vector đặc trưng 256 chiều (giả lập sequence embedding)
        - "disease" : 80  node, vector đặc trưng 64 chiều  (giả lập ontology embedding)

    Và các loại cạnh (edge type) mô phỏng quan hệ sinh học:
        - ("drug", "binds", "protein")
        - ("protein", "rev_binds", "drug")
        - ("protein", "associated_with", "disease")
        - ("disease", "rev_associated_with", "protein")
        - ("drug", "treats", "disease")   -> đây là quan hệ ta thường muốn
          dự đoán (drug repurposing / drug-disease link prediction)
    """
    data = HeteroData()

    num_drugs, num_proteins, num_diseases = 200, 150, 80
    drug_dim, protein_dim, disease_dim = 128, 256, 64

    data["drug"].x = torch.randn(num_drugs, drug_dim)
    data["protein"].x = torch.randn(num_proteins, protein_dim)
    data["disease"].x = torch.randn(num_diseases, disease_dim)

    # Effective or not lable generation
    data["drug"].y = torch.randint(0, 2, (num_drugs,))

    perm = torch.randperm(num_drugs)
    n_train = int(0.70 * num_drugs)
    n_val = int(0.15 * num_drugs)

    train_mask = torch.zeros(num_drugs, dtype=torch.bool)
    val_mask = torch.zeros(num_drugs, dtype=torch.bool)
    test_mask = torch.zeros(num_drugs, dtype=torch.bool)

    train_mask[perm[:n_train]] = True
    val_mask[perm[n_train:n_train + n_val]] = True
    test_mask[perm[n_train + n_val:]] = True

    data["drug"].train_mask = train_mask
    data["drug"].val_mask = val_mask
    data["drug"].test_mask = test_mask

    # bind edge
    num_dp_edges = 600
    src_dp = torch.randint(0, num_drugs, (num_dp_edges,))
    dst_dp = torch.randint(0, num_proteins, (num_dp_edges,))
    data["drug", "binds", "protein"].edge_index = torch.stack([src_dp, dst_dp], dim=0)
    data["protein", "rev_binds", "drug"].edge_index = torch.stack([dst_dp, src_dp], dim=0)

    # 2 way  associated_with
    num_pd_edges = 400
    src_pd = torch.randint(0, num_proteins, (num_pd_edges,))
    dst_pd = torch.randint(0, num_diseases, (num_pd_edges,))
    data["protein", "associated_with", "disease"].edge_index = torch.stack([src_pd, dst_pd], dim=0)
    data["disease", "rev_associated_with", "protein"].edge_index = torch.stack([dst_pd, src_pd], dim=0)

    # treat edge
    num_dd_edges = 250
    src_dd = torch.randint(0, num_drugs, (num_dd_edges,))
    dst_dd = torch.randint(0, num_diseases, (num_dd_edges,))
    data["drug", "treats", "disease"].edge_index = torch.stack([src_dd, dst_dd], dim=0)
    data["disease", "rev_treats", "drug"].edge_index = torch.stack([dst_dd, src_dd], dim=0)

    return data

if __name__ == "__main__":
    print(build_dummy_heterodata())
