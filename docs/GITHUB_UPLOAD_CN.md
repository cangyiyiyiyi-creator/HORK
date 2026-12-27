# 上传 GitHub

目标仓库：[`cangyiyiyiyi-creator/HORK`](https://github.com/cangyiyiyiyi-creator/HORK)。方法名为 HOKR，沿用用户指定的仓库名 HORK。

网页上传：新建仓库，进入 **Add file → Upload files**，把本文件夹内的文件及子目录拖进去，填写提交说明后保存。桌面文件夹名字不必作为仓库内的额外一层。

使用 Git：在本目录打开终端，先完成本机 Git 身份和 GitHub SSH 登录，再执行以下命令。若本目录已有 `.git/`，从 `git status` 检查现有状态后继续提交即可。

```bash
git init
git add .
git commit -m "Add HOKR source and reproducibility materials"
git branch -M main
git remote add origin git@github.com:cangyiyiyiyi-creator/HORK.git
git push -u origin main
```

通过 Git 上传可以一并提交 `.gitignore`、`.gitattributes` 等隐藏文件。`.gitattributes` 用于保留历史源码的原始换行字节，便于 SHA256 核验。

建议仓库简介：`HOKR code and saved-result reproducibility materials for tropospheric NO2 reconstruction.`

根目录 `LICENSE` 指定了 MIT License，仅适用于仓库代码。仓库可用性说明应写明源码与逐案例误差复算已提供，原始数据、模型权重及完整预测另行提供；不要把它描述为已验证的完整端到端重训包。
