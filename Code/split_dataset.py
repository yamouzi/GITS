import os
import random
import shutil

DATA_DIR = "/path/to/data/AerialTrees/treeinstanceloaderfused/raw"

OUTPUT_DIR = None

TRAIN_RATIO = 0.8
VAL_RATIO = 0
TEST_RATIO = 0.2

SEED = 42

DRY_RUN = False

DELETE_ORIGINAL = False


def get_ply_files(directory):
    ply_files = []
    for f in os.listdir(directory):
        if f.endswith('.ply'):
            ply_files.append(f)
    return sorted(ply_files)


def remove_split_suffix(filename):
    name = filename[:-4]
    if name.endswith('_train'):
        name = name[:-6]
    elif name.endswith('_val'):
        name = name[:-4]
    elif name.endswith('_test'):
        name = name[:-5]
    return name + '.ply'


def split_dataset(ply_files, train_ratio, val_ratio, test_ratio, seed):
    random.seed(seed)

    clean_files = [remove_split_suffix(f) for f in ply_files]
    unique_files = list(dict.fromkeys(clean_files))

    shuffled = unique_files.copy()
    random.shuffle(shuffled)

    n = len(shuffled)
    train_end = int(n * train_ratio)
    val_end = train_end + int(n * val_ratio)

    train_files = shuffled[:train_end]
    val_files = shuffled[train_end:val_end]
    test_files = shuffled[val_end:]

    return train_files, val_files, test_files


def main():
    print("=" * 60)
    print("数据集划分脚本")
    print("=" * 60)

    if not os.path.exists(DATA_DIR):
        print(f"错误: 数据目录不存在: {DATA_DIR}")
        return

    ply_files = get_ply_files(DATA_DIR)
    if not ply_files:
        print(f"错误: 目录中没有PLY文件: {DATA_DIR}")
        return

    print(f"\n配置信息:")
    print(f"  数据目录: {DATA_DIR}")
    print(f"  输出目录: {OUTPUT_DIR if OUTPUT_DIR else '原地重命名'}")
    print(f"  划分比例: Train={TRAIN_RATIO*100}%, Val={VAL_RATIO*100}%, Test={TEST_RATIO*100}%")
    print(f"  随机种子: {SEED}")
    print(f"  预览模式: {'是' if DRY_RUN else '否'}")

    total_ratio = TRAIN_RATIO + VAL_RATIO + TEST_RATIO
    if abs(total_ratio - 1.0) > 0.001:
        print(f"\n错误: 比例之和应为1.0，当前为 {total_ratio}")
        return

    train_files, val_files, test_files = split_dataset(
        ply_files, TRAIN_RATIO, VAL_RATIO, TEST_RATIO, SEED
    )

    print(f"\n划分结果:")
    print(f"  训练集: {len(train_files)} 个文件")
    print(f"  验证集: {len(val_files)} 个文件")
    print(f"  测试集: {len(test_files)} 个文件")
    print(f"  总计: {len(train_files) + len(val_files) + len(test_files)} 个文件")

    print(f"\n{'='*60}")
    print("详细文件列表:")
    print("=" * 60)

    print(f"\n【训练集】({len(train_files)} 个):")
    for f in train_files:
        new_name = f[:-4] + ".ply"
        print(f"  {f} -> {new_name}")

    print(f"\n【验证集】({len(val_files)} 个):")
    for f in val_files:
        new_name = f[:-4] + "_val.ply"
        print(f"  {f} -> {new_name}")

    print(f"\n【测试集】({len(test_files)} 个):")
    for f in test_files:
        new_name = f[:-4] + "_test.ply"
        print(f"  {f} -> {new_name}")

    if DRY_RUN:
        print(f"\n{'='*60}")
        print("预览模式 - 未执行实际操作")
        print("如需执行，请将脚本中的 DRY_RUN 设为 False")
        print("=" * 60)
        return

    print(f"\n{'='*60}")
    print("执行操作...")
    print("=" * 60)

    output_dir = OUTPUT_DIR if OUTPUT_DIR else DATA_DIR

    if OUTPUT_DIR and not os.path.exists(OUTPUT_DIR):
        os.makedirs(OUTPUT_DIR)
        print(f"创建输出目录: {OUTPUT_DIR}")

    for f in train_files:
        src = os.path.join(DATA_DIR, f)
        dst = os.path.join(output_dir, f[:-4] + ".ply")
        if src != dst:
            if OUTPUT_DIR:
                shutil.copy2(src, dst)
            else:
                os.rename(src, dst)

    for f in val_files:
        src = os.path.join(DATA_DIR, f)
        dst = os.path.join(output_dir, f[:-4] + "_val.ply")
        if OUTPUT_DIR:
            shutil.copy2(src, dst)
        else:
            os.rename(src, dst)

    for f in test_files:
        src = os.path.join(DATA_DIR, f)
        dst = os.path.join(output_dir, f[:-4] + "_test.ply")
        if OUTPUT_DIR:
            shutil.copy2(src, dst)
        else:
            os.rename(src, dst)

    if DELETE_ORIGINAL and OUTPUT_DIR:
        print("删除原始文件...")
        for f in ply_files:
            os.remove(os.path.join(DATA_DIR, f))

    print("\n完成！")
    print(f"处理后的文件位于: {output_dir}")

    print(f"\n{'='*60}")
    print("后续操作:")
    print("=" * 60)
    print("1. 删除已生成的预处理文件:")
    print(f"   rm -rf {os.path.dirname(DATA_DIR)}/processed_0.2")
    print("2. 重新运行训练脚本:")
    print("   python train.py")
    print("=" * 60)


if __name__ == "__main__":
    main()
