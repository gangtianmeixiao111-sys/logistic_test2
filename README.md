# 二分类预测模型 · Streamlit 计算器

## 读懂计算结果

默认使用报告的最终模型。多模型任务可切换到本次拟合的其他模型作探索性对照，离线 HTML 对应最终模型。变量和单位以建模时的定义为准。载入示例使用训练范围内的合成输入，不代表一名实际患者。模型分层界点和二分类阈值为各自的预设值，使用未舍入概率判定。没有医学处置含义。

Logistic 系列的分值轴按各原始变量可达到的系数贡献范围换算。超出训练范围时隐藏列线图。SHAP 按原始变量整组替换，以训练中位数和众数组合的参考概率为起点。相异变量不超过 8 个时枚举所有组合，更多时采用固定种子的 16 对正反排列估计。贡献以百分点计，可能不同于报告中按训练背景估计的 SHAP 或对数优势尺度贡献。变量贡献不代表因果效应。

## 在本机试用

解压后进入包含 app.py 的目录。使用 Python 3.12 及独立虚拟环境，依次运行

    python -m pip install -r requirements.txt
    python -m streamlit run app.py

## 发布到 Streamlit Community Cloud

1. 先确认有权发布模型及字段。包内含所导出各模型的参数、变量名、单位、类别、训练范围、汇总参考值和分层设置。原型 KNN 还含每组至少 5 条训练记录的汇总中心和平均事件率。模型参数仍可能保留训练样本的信息。
2. 将解压后的内容放到 GitHub 仓库根目录。保留 app.py、predict.py、model.json、requirements.txt 和 .streamlit/config.toml 的相对位置。
3. 登录 https://share.streamlit.io ，选择创建应用，指定仓库和分支，入口填写 app.py。选择 Python 3.12，核对可见范围后部署。
4. 用相同的模拟输入，对照本次下载的离线计算器核实结果。模型更新后请整包替换。

Streamlit 所在服务器会接收输入。请勿上传原始数据或在公共服务中输入个人信息。
如需仅在浏览器本地计算，请使用单独下载的 calculator.html。
仅供研究演示，使用前需核实事件编码、变量单位、目标人群和外部验证结果。

[官方部署说明](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)
