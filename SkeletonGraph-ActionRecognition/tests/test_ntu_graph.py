from src.data.ntu_graph import NTUGraph, NTU_BONE_PARENT

def main():
    g = NTUGraph()
    print("Adjacency shape:", g.A.shape)
    print("Num bones:", len(NTU_BONE_PARENT))

if __name__ == "__main__":
    main()
