# CmIVTP: Cross-modal Interaction-based Vessel Trajectory Prediction for Maritime Intelligence

Abstract
Maritime intelligent transportation systems (MITS) are essential for ensuring navigation safety and efficiency in busy waterways. However, accurate vessel trajectory prediction remains challenging due to the limitations of single-source data. Automatic identification system (AIS) data is often sparse or unavailable for small vessels, while closed-circuit television (CCTV) data alone cannot fully capture dynamic vessel behavior. To mitigate these challenges, we propose a cross-modal interaction-based vessel trajectory prediction (named CmIVTP) framework to model the intricate interactions between vessel dynamics and environmental constraints. Specifically, we introduce a target-aware scene encoder to extract scene semantic features, effectively capturing vessel-environment interactions and enhancing trajectory prediction accuracy. In addition, we propose a cross-modal interaction transformer, which integrates AIS-derived motion features, CCTV-based environmental features, and scene representations. It leverages cross-modal attention mechanisms to simultaneously capture intra-modal semantics and inter-modal interactions, ensuring dynamically consistent and environmentally feasible predictions. Furthermore, we construct a vessel group trajectory bank by clustering historical AIS trajectories into representative motion patterns, providing an efficient and scalable approach for candidate trajectory generation. Additionally, we introduce the maritime multimodal dataset plus (named Maritime-MmD$^+$), a large-scale dataset that synchronizes AIS data and CCTV video data, providing robust support for multimodal trajectory prediction research. Extensive experiments demonstrate that CmIVTP achieves better performance on multimodal-driven vessel trajectory prediction benchmarks.

The final version of our code will be released before June 15th.

Our data has been fully compiled; however, due to certain limitations, it cannot be released publicly in its entirety. Please contact the authors if needed.
Currently, we will release 80 minutes of data from Area I. This data can be used for testing object detection, semantic segmentation, object fusion, and simple data prediction.
You can download it from "https://drive.google.com/file/d/1-7SunPp50mptNa8PkDipTkalR4VpWhtV/view?usp=sharing"

<div align="center">
  <img width="600" alt="Figure01" src="https://github.com/user-attachments/assets/3d1ccb99-1d96-4ac9-a700-728fe8eec87c" />
  <br>
  <p align="left" width="600">
    <br>
    <strong>Fig. 1</strong> The MITS integrates advanced infrastructure and artificial intelligence-driven analytics to enable cross-modal interaction-based vessel trajectory prediction (e.g., using AIS and CCTV data), ultimately enhancing maritime intelligence and MASS operations for safe, sustainable navigation.
  </p>
</div>

<div align="center">
  <img alt="Figure02" src="https://github.com/user-attachments/assets/7d0ad0d8-f233-4167-9cb0-9cc90e6c4ffa" />
  <br>
  <p align="left">
    <br>
    <strong>Fig. 2</strong> The flowchart of the proposed cross-modal interaction-based vessel trajectory prediction (named CmIVTP) framework. It consists of four main modules: the visual scene target-aware encoder (VSTaE) to extract environmental interaction features, the cross-modal interaction-based encoder (CmIE) to fuse AIS and CCTV data for modeling complex interactions, and the uncertainty-aware variational decoder (UaVD) to generate future trajectories. Additionally, a vessel group trajectory bank (VGTB) is constructed to improve the efficiency and accuracy of trajectory generation.
  </p>
</div>


Our dataset will be fully released to the public on December 31, 2027. If you need early access, please reach out to us at louisyuxulu@gmail.com; we can share the data with you in advance once we have communicated and verified that data security protocols are met.
