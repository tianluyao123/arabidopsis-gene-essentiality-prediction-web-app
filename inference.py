import torch
import numpy as np
from Bio import SeqIO
from Bio.Seq import Seq
import io
import os
import joblib
import json
from model import SimpleModel
import torch.nn.functional as F
from torch_geometric.data import Data
import warnings

warnings.filterwarnings('ignore')


# ========== 配置参数（与训练时完全一致）==========
class Config:
    K = 3
    D = 4
    SEQ_MAX_LEN = 1900
    MAIN_FEAT_DIM = 640  # 主特征降维后维度
    BIO_FEATURE_DIM = 128  # 生物特征降维后维度
    RAW_BIO_FEATURE_DIM = 384  # 原始生物特征维度（256+128）
    USE_BIO_FEATURES = True
    MIN_KMER_COUNT = 2
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 模型文件路径
    MODEL_PATH = "models/final_best_model.pth"
    MAIN_REDUCER_PATH = "models/main_reducer.pkl"
    BIO_REDUCER_PATH = "models/bio_reducer.pkl"
    CONFIG_PATH = "models/model_config.json"


# ========== 序列处理工具（与训练时一致）==========
class SequenceProcessor:
    def __init__(self, max_len: int, strategy: str = "smart"):
        self.max_len = max_len
        self.strategy = strategy

    def process(self, seq_str: str) -> str:
        seq_str = seq_str.upper()
        if len(seq_str) > self.max_len:
            return self._truncate_sequence(seq_str)
        elif len(seq_str) < self.max_len:
            return self._pad_sequence(seq_str)
        else:
            return seq_str

    def _truncate_sequence(self, seq_str: str) -> str:
        if self.strategy == "smart":
            start = (len(seq_str) - self.max_len) // 2
            return seq_str[start:start + self.max_len]
        else:
            return seq_str[-self.max_len:]

    def _pad_sequence(self, seq_str: str) -> str:
        if self.strategy == "smart":
            total_pad = self.max_len - len(seq_str)
            left_pad = total_pad // 2
            return "N" * left_pad + seq_str + "N" * (total_pad - left_pad)
        else:
            return seq_str + "N" * (self.max_len - len(seq_str))


# ========== K-mer特征编码（与训练时完全一致）==========
def _num_transfer(seq: str) -> str:
    seq = seq.upper()
    seq = seq.replace("A", "0").replace("C", "1").replace("G", "2").replace("T", "3")
    return "".join(filter(str.isdigit, seq))


def _num_transfer_loc(num_seq: str, K: int) -> list:
    loc = []
    seq_len = len(num_seq)
    if seq_len < K:
        num_seq = num_seq.ljust(K, "0")
        seq_len = K
    for i in range(seq_len - K + 1):
        kmer_val = int(num_seq[i:i + K], base=4)
        loc.append(kmer_val)
    return loc


def _count_kmer_occurrence(loc_list: list, num_kmer: int) -> np.ndarray:
    count = np.zeros(num_kmer, dtype=int)
    for loc in loc_list:
        if loc < num_kmer:
            count[loc] += 1
    return count


def _loc_transfer_matrix(loc_list: list, dis: list, K: int, seq_length: int) -> np.ndarray:
    num_kmer = 4 ** K
    matrix = np.zeros((num_kmer, num_kmer), dtype=np.float32)
    num = 0
    dis_val = dis[0]
    valid_len = len(loc_list) - K - dis_val

    if valid_len > 0:
        for i in range(valid_len):
            idx1 = loc_list[i]
            idx2 = loc_list[i + K + dis_val]
            if idx1 < num_kmer and idx2 < num_kmer:
                matrix[idx1][idx2] += 1
        num = max(1, seq_length - 2 * K - dis_val + 1)
    return matrix / num if num != 0 else matrix


def matrix_encoding_no_bio(seq: str, K: int, d: int) -> tuple:
    """
    完整的k-mer矩阵编码（与训练时完全一致）
    返回: (main_feat, kmer_count)
    main_feat: 原始特征向量（16384维当K=3,D=4时）
    kmer_count: k-mer计数
    """
    seq = seq.upper()
    seq_length = len(seq)
    num_seq = _num_transfer(seq) or "0" * K
    loc_list = _num_transfer_loc(num_seq, K)

    d = min(d, 4)
    dis_list = [[0], [1], [3], [5]][:d]

    num_kmer = 4 ** K
    kmer_features = []

    for dis in dis_list:
        matrix = _loc_transfer_matrix(loc_list, dis, K, seq_length)
        flattened_matrix = matrix.flatten()
        kmer_features.append(flattened_matrix)

    if kmer_features:
        main_feat = np.hstack(kmer_features) * 100
    else:
        main_feat = np.zeros(num_kmer * num_kmer * d, dtype=np.float32)

    kmer_count = _count_kmer_occurrence(loc_list, num_kmer)

    return main_feat.astype(np.float32), kmer_count


# ========== 生物特征提取（与训练时完全一致）==========
class BioFeatureExtractor:
    def __init__(self):
        # 氨基酸分组（与训练时一致）
        self.amino_acid_groups = {
            'hydrophobic': ['A', 'V', 'L', 'I', 'P', 'F', 'W', 'M'],
            'hydrophilic': ['R', 'N', 'D', 'Q', 'E', 'K', 'H'],
            'neutral': ['S', 'T', 'Y', 'C', 'G'],
            'aromatic': ['F', 'W', 'Y'],
            'charged_positive': ['R', 'K', 'H'],
            'charged_negative': ['D', 'E'],
            'tiny': ['A', 'G', 'S'],
            'small': ['A', 'G', 'S', 'C', 'T', 'D', 'N', 'V'],
            'large': ['R', 'K', 'E', 'Q', 'H', 'W', 'Y', 'F', 'M', 'I', 'L']
        }

        # 氨基酸理化属性（与训练时一致）
        self.aa_properties = {
            'A': {'mw': 89.09, 'hydrophobicity': 0.62, 'pi': 6.0, 'volume': 88.6},
            'R': {'mw': 174.20, 'hydrophobicity': -2.53, 'pi': 10.76, 'volume': 173.4},
            'N': {'mw': 132.12, 'hydrophobicity': -0.78, 'pi': 5.41, 'volume': 114.1},
            'D': {'mw': 133.10, 'hydrophobicity': -0.90, 'pi': 2.77, 'volume': 111.1},
            'C': {'mw': 121.15, 'hydrophobicity': 0.29, 'pi': 5.07, 'volume': 108.5},
            'Q': {'mw': 146.15, 'hydrophobicity': -0.85, 'pi': 5.65, 'volume': 143.8},
            'E': {'mw': 147.13, 'hydrophobicity': -0.74, 'pi': 3.22, 'volume': 138.4},
            'G': {'mw': 75.07, 'hydrophobicity': 0.48, 'pi': 5.97, 'volume': 60.1},
            'H': {'mw': 155.16, 'hydrophobicity': -0.40, 'pi': 7.59, 'volume': 153.2},
            'I': {'mw': 131.17, 'hydrophobicity': 1.38, 'pi': 6.02, 'volume': 166.7},
            'L': {'mw': 131.17, 'hydrophobicity': 1.06, 'pi': 5.98, 'volume': 166.7},
            'K': {'mw': 146.19, 'hydrophobicity': -1.50, 'pi': 9.74, 'volume': 168.6},
            'M': {'mw': 149.21, 'hydrophobicity': 0.64, 'pi': 5.74, 'volume': 162.9},
            'F': {'mw': 165.19, 'hydrophobicity': 1.19, 'pi': 5.48, 'volume': 189.9},
            'P': {'mw': 115.13, 'hydrophobicity': 0.12, 'pi': 6.30, 'volume': 112.7},
            'S': {'mw': 105.09, 'hydrophobicity': -0.18, 'pi': 5.68, 'volume': 89.0},
            'T': {'mw': 119.12, 'hydrophobicity': -0.05, 'pi': 5.60, 'volume': 116.1},
            'W': {'mw': 204.23, 'hydrophobicity': 0.81, 'pi': 5.89, 'volume': 227.8},
            'Y': {'mw': 181.19, 'hydrophobicity': 0.26, 'pi': 5.66, 'volume': 193.6},
            'V': {'mw': 117.15, 'hydrophobicity': 1.08, 'pi': 5.96, 'volume': 140.0}
        }

    def extract_cds_features(self, cds_seq: str) -> np.ndarray:
        """提取完整的CDS特征（256维，与训练时一致）"""
        features = []

        if not cds_seq:
            return np.zeros(256, dtype=np.float32)

        seq_len = len(cds_seq)

        # 1. GC含量相关特征（4维）
        gc_content = (cds_seq.count('G') + cds_seq.count('C')) / seq_len
        at_content = (cds_seq.count('A') + cds_seq.count('T')) / seq_len
        gc_skew = (cds_seq.count('G') - cds_seq.count('C')) / (cds_seq.count('G') + cds_seq.count('C') + 1e-8)
        at_skew = (cds_seq.count('A') - cds_seq.count('T')) / (cds_seq.count('A') + cds_seq.count('T') + 1e-8)
        features.extend([gc_content, at_content, gc_skew, at_skew])

        # 2. 单核苷酸频率（4维）
        nucleotides = ['A', 'C', 'G', 'T']
        for nt in nucleotides:
            features.append(cds_seq.count(nt) / seq_len)

        # 3. 完整二核苷酸频率（16维）
        di_nucleotides = [a + b for a in nucleotides for b in nucleotides]
        total_pairs = max(1, seq_len - 1)
        for di in di_nucleotides:
            features.append(cds_seq.count(di) / total_pairs)

        # 4. 三核苷酸频率（前16个）（16维）
        tri_nucleotides = [a + b + c for a in nucleotides for b in nucleotides for c in nucleotides][:16]
        total_triplets = max(1, seq_len - 2)
        for tri in tri_nucleotides:
            features.append(cds_seq.count(tri) / total_triplets)

        # 5. 序列长度特征（3维）
        features.extend([
            seq_len / 1000.0,
            np.log(seq_len + 1),
            seq_len / 3000.0
        ])

        # 6. 密码子使用特征（5维）
        if seq_len >= 3:
            codons = [cds_seq[i:i + 3] for i in range(0, seq_len - 2, 3)]
            codon_count = len(codons)
            if codon_count > 0:
                unique_codons = len(set(codons))
                codon_diversity = unique_codons / codon_count
                effective_codons = 1 / sum((codons.count(codon) / codon_count) ** 2 for codon in set(codons))

                start_codons = ['ATG']
                stop_codons = ['TAA', 'TAG', 'TGA']
                start_count = sum(1 for codon in codons if codon in start_codons)
                stop_count = sum(1 for codon in codons if codon in stop_codons)

                features.extend([
                    codon_diversity,
                    effective_codons / 61.0,
                    start_count / codon_count,
                    stop_count / codon_count,
                    codon_count / 100.0
                ])
            else:
                features.extend([0.0, 0.0, 0.0, 0.0, 0.0])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0])

        # 7. ORF相关特征（5维）
        orf_features = self._extract_orf_features(cds_seq)
        features.extend(orf_features)

        # 8. 重复序列特征（2维）
        repeat_features = self._extract_repeat_features(cds_seq)
        features.extend(repeat_features)

        # 9. 序列复杂性特征（3维）
        complexity_features = self._extract_complexity_features(cds_seq)
        features.extend(complexity_features)

        # 填充或截断到256维
        if len(features) < 256:
            features.extend([0.0] * (256 - len(features)))
        elif len(features) > 256:
            features = features[:256]

        return np.array(features, dtype=np.float32)

    def _extract_orf_features(self, seq: str) -> list:
        """ORF特征提取（与训练时一致）"""
        features = []

        if len(seq) < 6:
            return [0.0] * 5

        start_codons = ['ATG']
        stop_codons = ['TAA', 'TAG', 'TGA']

        orf_lengths = []
        orf_counts = [0, 0, 0]

        for frame in range(3):
            current_orf = 0
            in_orf = False
            frame_orf_count = 0

            for i in range(frame, len(seq) - 2, 3):
                codon = seq[i:i + 3]
                if codon in start_codons and not in_orf:
                    in_orf = True
                    current_orf = 1
                elif codon in stop_codons and in_orf:
                    in_orf = False
                    orf_lengths.append(current_orf)
                    frame_orf_count += 1
                    current_orf = 0
                elif in_orf:
                    current_orf += 1

            orf_counts[frame] = frame_orf_count

        max_orf = max(orf_lengths) if orf_lengths else 0
        avg_orf = np.mean(orf_lengths) if orf_lengths else 0
        total_orfs = len(orf_lengths)

        features.extend([
            max_orf / 100.0,
            avg_orf / 50.0,
            total_orfs / 10.0,
            sum(orf_counts) / 10.0,
            max(orf_counts) / 5.0
        ])

        return features

    def _extract_repeat_features(self, seq: str) -> list:
        """重复序列特征（与训练时一致）"""
        features = []

        repeat_units = ['AT', 'GC', 'AC', 'GT', 'AG', 'CT']
        total_repeats = 0

        for unit in repeat_units:
            count = 0
            i = 0
            while i < len(seq) - 1:
                if seq[i:i + 2] == unit:
                    count += 1
                    i += 2
                else:
                    i += 1
            total_repeats += count

        features.extend([
            total_repeats / len(seq) if len(seq) > 0 else 0.0,
            (seq.count('A' * 3) + seq.count('T' * 3) + seq.count('C' * 3) + seq.count('G' * 3)) / len(seq) if len(
                seq) > 0 else 0.0
        ])

        return features

    def _extract_complexity_features(self, seq: str) -> list:
        """序列复杂性特征（与训练时一致）"""
        if len(seq) == 0:
            return [0.0, 0.0, 0.0]

        nucleotide_counts = [seq.count(nt) for nt in ['A', 'C', 'G', 'T']]
        total = sum(nucleotide_counts)
        entropy = 0.0
        for count in nucleotide_counts:
            if count > 0:
                p = count / total
                entropy -= p * np.log2(p)
        entropy /= 2.0

        window_size = min(100, len(seq) // 3)
        gc_variation = 0.0
        if window_size > 0:
            gc_contents = []
            for i in range(0, len(seq) - window_size + 1, window_size):
                window = seq[i:i + window_size]
                gc_content = (window.count('G') + window.count('C')) / len(window)
                gc_contents.append(gc_content)
            if len(gc_contents) > 1:
                gc_variation = np.std(gc_contents)

        uniformity = len(set(seq)) / len(seq) if len(seq) > 0 else 0.0

        return [entropy, gc_variation, uniformity]

    def extract_aa_features(self, aa_seq: str) -> np.ndarray:
        """提取完整的氨基酸特征（128维，与训练时一致）"""
        features = []

        if not aa_seq or len(aa_seq) == 0:
            return np.zeros(128, dtype=np.float32)

        total = len(aa_seq)

        # 1. 完整氨基酸组成（20维）
        aa_list = 'ACDEFGHIKLMNPQRSTVWY'
        for aa in aa_list:
            features.append(aa_seq.count(aa) / total)

        # 2. 完整氨基酸分组频率（9维）
        for group_name, group_aa in self.amino_acid_groups.items():
            count = sum(1 for aa in aa_seq if aa in group_aa)
            features.append(count / total)

        # 3. 完整二肽频率（20维）
        representative_aa = ['A', 'L', 'V', 'G', 'E', 'K', 'R', 'D', 'S', 'T', 'I', 'F', 'Y', 'N', 'Q', 'H', 'M', 'P',
                             'W', 'C']
        dipeptides = [a + b for a in representative_aa for b in representative_aa][:20]

        total_pairs = max(1, len(aa_seq) - 1)
        for di in dipeptides:
            count = 0
            for i in range(len(aa_seq) - 1):
                if aa_seq[i:i + 2] == di:
                    count += 1
            features.append(count / total_pairs)

        # 4. 完整物理化学属性（5维）
        mw_sum = 0
        hydrophobicity_sum = 0
        pi_sum = 0
        volume_sum = 0

        valid_aa_count = 0
        for aa in aa_seq:
            if aa in self.aa_properties:
                props = self.aa_properties[aa]
                mw_sum += props['mw']
                hydrophobicity_sum += props['hydrophobicity']
                pi_sum += props['pi']
                volume_sum += props['volume']
                valid_aa_count += 1

        if valid_aa_count > 0:
            features.extend([
                mw_sum / valid_aa_count / 1000.0,
                hydrophobicity_sum / valid_aa_count,
                pi_sum / valid_aa_count / 10.0,
                volume_sum / valid_aa_count / 100.0,
                np.std([self.aa_properties[aa]['mw'] for aa in aa_seq if
                        aa in self.aa_properties]) / 100.0 if valid_aa_count > 1 else 0.0
            ])
        else:
            features.extend([0.0, 0.0, 0.0, 0.0, 0.0])

        # 5. 完整二级结构倾向性（3维）
        helix_formers = ['E', 'A', 'L', 'M', 'Q', 'K', 'R']
        sheet_formers = ['V', 'I', 'Y', 'F', 'W', 'T']
        coil_formers = ['G', 'P', 'S', 'D', 'N']

        helix_score = sum(1 for aa in aa_seq if aa in helix_formers) / len(aa_seq)
        sheet_score = sum(1 for aa in aa_seq if aa in sheet_formers) / len(aa_seq)
        coil_score = sum(1 for aa in aa_seq if aa in coil_formers) / len(aa_seq)
        features.extend([helix_score, sheet_score, coil_score])

        # 6. 完整疏水性特征（5维）
        hydrophobic_count = sum(1 for aa in aa_seq if aa in self.amino_acid_groups['hydrophobic'])
        hydrophilic_count = sum(1 for aa in aa_seq if aa in self.amino_acid_groups['hydrophilic'])
        charged_positive_count = sum(1 for aa in aa_seq if aa in self.amino_acid_groups['charged_positive'])
        charged_negative_count = sum(1 for aa in aa_seq if aa in self.amino_acid_groups['charged_negative'])

        features.extend([
            hydrophobic_count / total,
            hydrophilic_count / total,
            charged_positive_count / total,
            charged_negative_count / total,
            (charged_positive_count - charged_negative_count) / total
        ])

        # 7. 序列长度和复杂性特征（3维）
        features.extend([
            len(aa_seq) / 1000.0,
            len(set(aa_seq)) / len(aa_seq),
            len(aa_seq) / 500.0
        ])

        # 8. 特殊氨基酸比例（3维）
        cysteine_count = aa_seq.count('C')
        proline_count = aa_seq.count('P')
        glycine_count = aa_seq.count('G')

        features.extend([
            cysteine_count / total,
            proline_count / total,
            glycine_count / total
        ])

        # 填充或截断到128维
        if len(features) < 128:
            features.extend([0.0] * (128 - len(features)))
        elif len(features) > 128:
            features = features[:128]

        return np.array(features, dtype=np.float32)


# ========== 图构建（与训练时一致）==========
def build_sparse_bipartite_graph_with_bio(main_feat: np.ndarray, kmer_count: np.ndarray,
                                          bio_feat: np.ndarray, K: int, config: Config) -> Data:
    num_kmer = 4 ** K

    # 确保所有特征都是float32
    main_feat = main_feat.astype(np.float32)
    if bio_feat is not None and len(bio_feat) > 0:
        bio_feat = bio_feat.astype(np.float32)
        combined_feat = np.concatenate([main_feat, bio_feat])
        x_p = torch.tensor(combined_feat, dtype=torch.float32).unsqueeze(0)
    else:
        x_p = torch.tensor(main_feat, dtype=torch.float32).unsqueeze(0)

    x_f = torch.eye(num_kmer, dtype=torch.float32)

    valid_kmer_idx = np.where(kmer_count >= config.MIN_KMER_COUNT)[0]
    if len(valid_kmer_idx) == 0:
        valid_kmer_idx = np.arange(min(5, num_kmer))

    edge_index_pf = torch.tensor([[0] * len(valid_kmer_idx), valid_kmer_idx.tolist()], dtype=torch.long)
    edge_index_fp = torch.tensor([valid_kmer_idx.tolist(), [0] * len(valid_kmer_idx)], dtype=torch.long)

    return Data(
        x_p=x_p, x_f=x_f,
        edge_index_pf=edge_index_pf, edge_index_fp=edge_index_fp,
        num_nodes_p=1, num_nodes_f=num_kmer, num_nodes=1 + num_kmer,
        y=torch.tensor([0], dtype=torch.long)
    )


# ========== 预测器类 ==========
class Predictor:
    def __init__(self):
        print("正在加载模型和降维器...")

        # 1. 加载配置
        if os.path.exists(Config.CONFIG_PATH):
            with open(Config.CONFIG_PATH, 'r') as f:
                self.model_config = json.load(f)
            print(f"  ✓ 配置加载完成")

        # 2. 加载降维器
        if os.path.exists(Config.MAIN_REDUCER_PATH):
            reducer_data = joblib.load(Config.MAIN_REDUCER_PATH)
            self.main_scaler = reducer_data['scaler']
            self.main_pca = reducer_data['pca']
            print(f"  ✓ 主特征降维器加载完成：{self.main_pca.n_features_in_} -> {self.main_pca.n_components_}")
        else:
            raise FileNotFoundError(f"找不到主特征降维器：{Config.MAIN_REDUCER_PATH}")

        if os.path.exists(Config.BIO_REDUCER_PATH):
            reducer_data = joblib.load(Config.BIO_REDUCER_PATH)
            self.bio_scaler = reducer_data['scaler']
            self.bio_pca = reducer_data['pca']
            print(f"  ✓ 生物特征降维器加载完成：384 -> {self.bio_pca.n_components_}")
        else:
            raise FileNotFoundError(f"找不到生物特征降维器：{Config.BIO_REDUCER_PATH}")

        # 3. 加载模型
        self.model = SimpleModel(
            main_feat_dim=Config.MAIN_FEAT_DIM,
            bio_feat_dim=Config.BIO_FEATURE_DIM,
            gcn_hidden=256,
            gcn_layers=3,
            dropout=0.3
        ).to(Config.DEVICE)

        checkpoint = torch.load(Config.MODEL_PATH, map_location=Config.DEVICE)
        self.model.load_state_dict(checkpoint)
        self.model.eval()
        print(f"  ✓ 模型权重加载完成")

        # 4. 初始化处理器和提取器
        self.seq_processor = SequenceProcessor(Config.SEQ_MAX_LEN, strategy="smart")
        self.bio_extractor = BioFeatureExtractor()
        print(f"模型加载完成！设备：{Config.DEVICE}")

    def translate_cds(self, cds_seq: str) -> str:
        """将CDS序列翻译成蛋白质序列"""
        try:
            clean_seq = cds_seq.replace(' ', '').replace('\n', '').upper()

            # 确保长度是3的倍数
            remainder = len(clean_seq) % 3
            if remainder != 0:
                clean_seq = clean_seq[:-remainder]

            # 检查有效碱基
            valid_bases = set('ATCG')
            seq_bases = set(clean_seq)
            invalid_bases = seq_bases - valid_bases

            if invalid_bases:
                print(f"  - 警告：序列包含非标准碱基{invalid_bases}，将替换为A")
                for base in invalid_bases:
                    clean_seq = clean_seq.replace(base, 'A')

            seq = Seq(clean_seq)
            protein = seq.translate(to_stop=True)
            protein_str = str(protein)

            if len(protein_str) == 0:
                print("  - 警告：翻译结果为空")
                return ""

            print(f"  - 自动翻译成功：{len(clean_seq)}bp CDS → {len(protein_str)}个氨基酸")
            return protein_str

        except Exception as e:
            print(f"  - 翻译错误：{e}")
            return ""

    def predict(self, cds_seq: str, aa_seq: str = "") -> dict:
        """预测单条序列"""
        # 1. 处理CDS序列（填充/截断到1900bp）
        processed_seq = self.seq_processor.process(cds_seq)

        # 2. 提取k-mer特征（16384维）
        main_feat_raw, kmer_count = matrix_encoding_no_bio(processed_seq, Config.K, Config.D)

        # 3. 自动翻译蛋白质（如果没提供）
        if not aa_seq or len(aa_seq.strip()) == 0:
            aa_seq = self.translate_cds(cds_seq)

        # 4. 提取生物特征（384维：CDS 256 + AA 128）
        cds_features = self.bio_extractor.extract_cds_features(cds_seq)
        aa_features = self.bio_extractor.extract_aa_features(aa_seq)
        bio_feat_raw = np.concatenate([cds_features, aa_features])

        # 5. PCA降维
        # 主特征：16384 -> 640
        main_feat_scaled = self.main_scaler.transform(main_feat_raw.reshape(1, -1))
        main_feat_reduced = self.main_pca.transform(main_feat_scaled).flatten()

        # 生物特征：384 -> 128
        bio_feat_scaled = self.bio_scaler.transform(bio_feat_raw.reshape(1, -1))
        bio_feat_reduced = self.bio_pca.transform(bio_feat_scaled).flatten()

        # 6. 构建图数据
        data = build_sparse_bipartite_graph_with_bio(
            main_feat_reduced, kmer_count, bio_feat_reduced, Config.K, Config
        )
        data = data.to(Config.DEVICE)

        # 7. 预测
        with torch.no_grad():
            logits = self.model(data)
            probs = F.softmax(logits, dim=1)
            prob_essential = probs[0][1].item()
            pred_class = 1 if prob_essential > 0.5 else 0

        return {
            "probability": round(prob_essential, 4),
            "is_essential": bool(pred_class),
            "confidence": "高" if abs(prob_essential - 0.5) > 0.4 else "中" if abs(
                prob_essential - 0.5) > 0.2 else "低",
            "details": {
                "main_feat_dim": len(main_feat_reduced),
                "bio_feat_dim": len(bio_feat_reduced),
                "total_dim": len(main_feat_reduced) + len(bio_feat_reduced),
                "protein_length": len(aa_seq),
                "cds_length": len(cds_seq)
            }
        }


# 全局预测器实例
predictor = None


def init_predictor():
    global predictor
    if predictor is None:
        predictor = Predictor()
    return predictor
