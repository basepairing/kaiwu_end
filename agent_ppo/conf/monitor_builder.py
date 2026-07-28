#!/usr/bin/env python3
# -*- coding: UTF-8 -*-
###########################################################################
# Copyright © 1998 - 2026 Tencent. All Rights Reserved.
###########################################################################
"""
Author: Tencent AI Arena Authors
"""

from kaiwudrl.common.monitor.monitor_config_builder import MonitorConfigBuilder


def build_monitor():
    """
    # This function is used to create monitoring panel configurations for custom indicators.
    # 该函数用于创建自定义指标的监控面板配置。
    #
    # Panel organization (Phase-0: flat-ground gait shaping):
    # 面板组织（Phase-0 平地步态塑形）：
    #
    # Group 1: 算法指标   — PPO loss curves
    # Group 2: 速度跟踪   — velocity tracking rewards (primary positive signal)
    # Group 3: 姿态质量   — posture rewards (Phase-0 primary training objective)
    # Group 4: 步态质量   — gait quality rewards (Phase-0 secondary objective)
    # Group 5: 稳定/接触  — stability & contact penalties
    # Group 6: 关节/动作  — joint & action smoothness penalties
    # Group 7: 能耗       — energy / torque penalties (competition scoring)

    Returns:
        dict: monitor configuration dictionary
        返回值：监控配置字典
    """
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("四足机器人导航")
        # ==============================================================
        # Group 0: Training progress — reward-weight-agnostic convergence signals
        # Group 0: 训练进展 — 与 reward 权重无关的收敛信号
        #
        # mean_episode_length: average steps per episode.
        #   Monotonically rising → robot survives longer → genuine convergence.
        #   Plateau at low value → robot keeps falling → weight or algo problem.
        #
        # mean_episode_reward: cumulative reward summed over one episode.
        #   Combines all weighted terms; the one true "fitness" curve.
        #   Use this to compare runs with different weight configurations.
        #
        # mean_episode_length: 每 episode 的平均存活步数。
        #   单调上升 → 机器人越来越耐摔 → 真正收敛。
        #   早期很低并长期平台 → 机器人一直倒 → 权重或算法有问题。
        #
        # mean_episode_reward: 每 episode 全部加权奖励之和。
        #   是唯一综合所有项的真实适应度曲线，用来跨配置对比训练。
        # ==============================================================
        .add_group(group_name="训练进展", group_name_en="training_progress")
        .add_panel(name="平均 episode 步数", name_en="mean_episode_length", type="line")
            .add_metric(metrics_name="mean_episode_length",
                        expr="avg(mean_episode_length{})")
            .end_panel()
        .add_panel(name="每 episode 累计奖励", name_en="mean_episode_reward", type="line")
            .add_metric(metrics_name="mean_episode_reward",
                        expr="avg(mean_episode_reward{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 1: PPO algorithm loss curves
        # Group 1: PPO 算法损失曲线
        # ==============================================================
        .add_group(group_name="算法指标", group_name_en="algorithm")
        .add_panel(name="总损失", name_en="total_loss", type="line")
            .add_metric(metrics_name="total_loss", expr="avg(total_loss{})")
            .end_panel()
        .add_panel(name="价值损失", name_en="value_loss", type="line")
            .add_metric(metrics_name="value_loss", expr="avg(value_loss{})")
            .end_panel()
        .add_panel(name="策略损失", name_en="policy_loss", type="line")
            .add_metric(metrics_name="policy_loss", expr="avg(policy_loss{})")
            .end_panel()
        .add_panel(name="策略锚定损失", name_en="action_anchor_loss", type="line")
            .add_metric(metrics_name="action_anchor_loss", expr="avg(action_anchor_loss{})")
            .end_panel()
        .add_panel(name="参考策略KL", name_en="reference_policy_kl", type="line")
            .add_metric(metrics_name="reference_policy_kl", expr="avg(reference_policy_kl{})")
            .end_panel()
        .add_panel(name="单轮更新KL", name_en="ppo_update_kl", type="line")
            .add_metric(metrics_name="ppo_update_kl", expr="avg(ppo_update_kl{})")
            .end_panel()
        .add_panel(name="动态回拉强度", name_en="reference_anchor_alpha", type="line")
            .add_metric(metrics_name="reference_anchor_alpha", expr="avg(reference_anchor_alpha{})")
            .end_panel()
        .add_panel(name="熵损失", name_en="entropy_loss", type="line")
            .add_metric(metrics_name="entropy_loss", expr="avg(entropy_loss{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 2: Velocity tracking (primary positive reward signal)
        # Group 2: 速度跟踪（主正向奖励信号）
        # ==============================================================
        .add_group(group_name="速度跟踪", group_name_en="velocity_tracking")
        .add_panel(name="线速度跟踪", name_en="reward_track_lin_vel_xy", type="line")
            .add_metric(metrics_name="reward_track_lin_vel_xy",
                        expr="avg(reward_track_lin_vel_xy{})")
            .end_panel()
        .add_panel(name="偏航角速度跟踪", name_en="reward_track_ang_vel_z", type="line")
            .add_metric(metrics_name="reward_track_ang_vel_z",
                        expr="avg(reward_track_ang_vel_z{})")
            .end_panel()
        .add_panel(name="课程追踪比例", name_en="vel_curriculum_tracking_ratio", type="line")
            .add_metric(metrics_name="vel_curriculum_tracking_ratio",
                        expr="avg(vel_curriculum_tracking_ratio{})")
            .end_panel()
        .add_panel(name="速度课程等级", name_en="vel_curriculum_stage", type="line")
            .add_metric(metrics_name="vel_curriculum_stage",
                        expr="avg(vel_curriculum_stage{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 3: Posture quality (Phase-0 PRIMARY objective)
        # Group 3: 姿态质量（Phase-0 核心训练目标）
        # ==============================================================
        .add_group(group_name="姿态质量", group_name_en="posture_quality")
        .add_panel(name="机身水平姿态惩罚", name_en="reward_flat_orientation", type="line")
            .add_metric(metrics_name="reward_flat_orientation",
                        expr="avg(reward_flat_orientation{})")
            .end_panel()
        .add_panel(name="机身高度惩罚", name_en="reward_correct_base_height", type="line")
            .add_metric(metrics_name="reward_correct_base_height",
                        expr="avg(reward_correct_base_height{})")
            .end_panel()
        .add_panel(name="全身关节偏离惩罚", name_en="reward_joint_position_penalty", type="line")
            .add_metric(metrics_name="reward_joint_position_penalty",
                        expr="avg(reward_joint_position_penalty{})")
            .end_panel()
        .add_panel(name="侧向漂移惩罚", name_en="reward_base_lateral_vel", type="line")
            .add_metric(metrics_name="reward_base_lateral_vel",
                        expr="avg(reward_base_lateral_vel{})")
            .end_panel()
        .add_panel(name="pitch roll 角速度惩罚", name_en="reward_ang_vel_xy", type="line")
            .add_metric(metrics_name="reward_ang_vel_xy",
                        expr="avg(reward_ang_vel_xy{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 4: Gait quality (Phase-0 secondary objective)
        # Group 4: 步态质量（Phase-0 次要训练目标）
        # ==============================================================
        .add_group(group_name="步态质量", group_name_en="gait_quality")
        .add_panel(name="脚部滞空时间奖励", name_en="reward_feet_air_time", type="line")
            .add_metric(metrics_name="reward_feet_air_time",
                        expr="avg(reward_feet_air_time{})")
            .end_panel()
        .add_panel(name="关节速度惩罚", name_en="reward_dof_vel", type="line")
            .add_metric(metrics_name="reward_dof_vel",
                        expr="avg(reward_dof_vel{})")
            .end_panel()
        .add_panel(name="步态对称性惩罚", name_en="reward_air_time_variance_penalty", type="line")
            .add_metric(metrics_name="reward_air_time_variance_penalty",
                        expr="avg(reward_air_time_variance_penalty{})")
            .end_panel()
        .add_panel(name="平地对角步态惩罚", name_en="reward_flat_trot_pattern", type="line")
            .add_metric(metrics_name="reward_flat_trot_pattern",
                        expr="avg(reward_flat_trot_pattern{})")
            .end_panel()
        .add_panel(name="原地旋转惩罚", name_en="reward_pivot_turning", type="line")
            .add_metric(metrics_name="reward_pivot_turning",
                        expr="avg(reward_pivot_turning{})")
            .end_panel()
        .add_panel(name="脚部打滑惩罚", name_en="reward_feet_slide", type="line")
            .add_metric(metrics_name="reward_feet_slide",
                        expr="avg(reward_feet_slide{})")
            .end_panel()
        .add_panel(name="脚撞台阶边缘惩罚", name_en="reward_feet_stumble", type="line")
            .add_metric(metrics_name="reward_feet_stumble",
                        expr="avg(reward_feet_stumble{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 5: Stability & contact penalties
        # Group 5: 稳定性与接触惩罚
        # ==============================================================
        .add_group(group_name="稳定接触", group_name_en="stability_contact")
        .add_panel(name="垂直速度惩罚", name_en="reward_lin_vel_z", type="line")
            .add_metric(metrics_name="reward_lin_vel_z",
                        expr="avg(reward_lin_vel_z{})")
            .end_panel()
        .add_panel(name="非预期接触惩罚", name_en="reward_undesired_contacts", type="line")
            .add_metric(metrics_name="reward_undesired_contacts",
                        expr="avg(reward_undesired_contacts{})")
            .end_panel()
        .add_panel(name="终止惩罚", name_en="reward_termination", type="line")
            .add_metric(metrics_name="reward_termination",
                        expr="avg(reward_termination{})")
            .end_panel()
        .add_panel(name="关节位置极限惩罚", name_en="reward_dof_pos_limits", type="line")
            .add_metric(metrics_name="reward_dof_pos_limits",
                        expr="avg(reward_dof_pos_limits{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 6: Joint & action smoothness penalties
        # Group 6: 关节与动作平滑惩罚
        # ==============================================================
        .add_group(group_name="关节动作平滑", group_name_en="joint_action_smoothness")
        .add_panel(name="关节加速度惩罚", name_en="reward_joint_acc", type="line")
            .add_metric(metrics_name="reward_joint_acc",
                        expr="avg(reward_joint_acc{})")
            .end_panel()
        .add_panel(name="动作变化率惩罚 一阶", name_en="reward_action_rate", type="line")
            .add_metric(metrics_name="reward_action_rate",
                        expr="avg(reward_action_rate{})")
            .end_panel()
        .add_panel(name="动作平滑惩罚 二阶", name_en="reward_action_smoothness", type="line")
            .add_metric(metrics_name="reward_action_smoothness",
                        expr="avg(reward_action_smoothness{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # Group 7: Energy / torque (competition scoring items)
        # Group 7: 能耗 / 扭矩（赛题评分项）
        # ==============================================================
        .add_group(group_name="能耗扭矩", group_name_en="energy_torque")
        .add_panel(name="能耗惩罚", name_en="reward_energy", type="line")
            .add_metric(metrics_name="reward_energy",
                        expr="avg(reward_energy{})")
            .end_panel()
        .add_panel(name="关节扭矩惩罚", name_en="reward_joint_torques", type="line")
            .add_metric(metrics_name="reward_joint_torques",
                        expr="avg(reward_joint_torques{})")
            .end_panel()
        .end_group()

        # ==============================================================
        # ==============================================================
        # Group 8: RL navigation rewards
        # ==============================================================
        .add_group(group_name="RL导航", group_name_en="rl_navigation")
        .add_panel(name="前进头向", name_en="reward_forward_heading_velocity", type="line")
            .add_metric(metrics_name="reward_forward_heading_velocity",
                        expr="avg(reward_forward_heading_velocity{})")
            .end_panel()
        .add_panel(name="后退惩罚", name_en="reward_backward_penalty", type="line")
            .add_metric(metrics_name="reward_backward_penalty",
                        expr="avg(reward_backward_penalty{})")
            .end_panel()
        .add_panel(name="目标朝向", name_en="reward_goal_heading_alignment", type="line")
            .add_metric(metrics_name="reward_goal_heading_alignment",
                        expr="avg(reward_goal_heading_alignment{})")
            .end_panel()
        .add_panel(name="目标推进", name_en="reward_goal_velocity_projection", type="line")
            .add_metric(metrics_name="reward_goal_velocity_projection",
                        expr="avg(reward_goal_velocity_projection{})")
            .end_panel()
        .add_panel(name="逆向惩罚", name_en="reward_goal_backtrack_penalty", type="line")
            .add_metric(metrics_name="reward_goal_backtrack_penalty",
                        expr="avg(reward_goal_backtrack_penalty{})")
            .end_panel()
        .add_panel(name="接近目标", name_en="reward_approach_goal", type="line")
            .add_metric(metrics_name="reward_approach_goal",
                        expr="avg(reward_approach_goal{})")
            .end_panel()
        .add_panel(name="目标距离", name_en="reward_goal_distance", type="line")
            .add_metric(metrics_name="reward_goal_distance",
                        expr="avg(reward_goal_distance{})")
            .end_panel()
        .add_panel(name="到达目标", name_en="reward_reach_goal", type="line")
            .add_metric(metrics_name="reward_reach_goal",
                        expr="avg(reward_reach_goal{})")
            .end_panel()
        .add_panel(name="任务完成", name_en="reward_task_complete", type="line")
            .add_metric(metrics_name="reward_task_complete",
                        expr="avg(reward_task_complete{})")
            .end_panel()
        .add_panel(name="导航时间", name_en="reward_navigation_time", type="line")
            .add_metric(metrics_name="reward_navigation_time",
                        expr="avg(reward_navigation_time{})")
            .end_panel()
        .add_panel(name="撞墙惩罚", name_en="reward_wall_collision", type="line")
            .add_metric(metrics_name="reward_wall_collision",
                        expr="avg(reward_wall_collision{})")
            .end_panel()
        .add_panel(name="贴墙停滞", name_en="reward_wall_stall_penalty", type="line")
            .add_metric(metrics_name="reward_wall_stall_penalty",
                        expr="avg(reward_wall_stall_penalty{})")
            .end_panel()
        .add_panel(name="离墙惩罚", name_en="reward_wall_proximity", type="line")
            .add_metric(metrics_name="reward_wall_proximity",
                        expr="avg(reward_wall_proximity{})")
            .end_panel()
        .add_panel(name="空旷奖励", name_en="reward_open_space", type="line")
            .add_metric(metrics_name="reward_open_space",
                        expr="avg(reward_open_space{})")
            .end_panel()
        .add_panel(name="中心偏离", name_en="reward_corridor_centering", type="line")
            .add_metric(metrics_name="reward_corridor_centering",
                        expr="avg(reward_corridor_centering{})")
            .end_panel()
        .add_panel(name="探索奖励", name_en="reward_directed_exploration", type="line")
            .add_metric(metrics_name="reward_directed_exploration",
                        expr="avg(reward_directed_exploration{})")
            .end_panel()
        .add_panel(name="停滞惩罚", name_en="reward_stuck_penalty", type="line")
            .add_metric(metrics_name="reward_stuck_penalty",
                        expr="avg(reward_stuck_penalty{})")
            .end_panel()
        .end_group()

        # Group 9: Physical observations (SI units, weight-independent)
        # Group 8: 物理观测量（SI 单位，与 reward 权重无关）
        #
        # These panels show the *physical* quantities that the reward functions
        # operate on, NOT the weighted reward values.  They let you answer
        # "is the robot actually converging in terms of real physics?"
        # independently of whether you've tuned the reward weights well.
        #
        # 这些面板显示奖励函数实际计算所用的物理量（SI 单位），
        # 而非加权后的奖励值。用于独立于权重设置判断"机器人物理收敛了吗"。
        #
        # obs_lin_vel_x_error: mean |cmd_vx - actual_vx| (m/s)
        #   → 速度追踪误差（前向）；收敛后应趋近 0 m/s。
        #     值持续 >0.3 m/s 且 reward 已平台 → 权重可能有矛盾梯度。
        #
        # obs_lin_vel_y_error: mean |cmd_vy - actual_vy| (m/s)
        #   → 速度追踪误差（侧向）；正常约 0.1 m/s 以内。
        #
        # obs_actual_vel_x: mean actual forward speed (m/s)
        #   → 机器人实际平均前向速度；Stage-0 目标 0.25 m/s，随阶段升高。
        #
        # obs_base_height: mean base height (m)
        #   → 机身高度均值；目标 0.38 m。
        #     偏低说明腿弯曲不足（或摔倒率高）；偏高说明过度伸展。
        #
        # obs_ang_vel_xy: mean |ω_pitch, ω_roll| magnitude (rad/s)
        #   → pitch/roll 角速度幅值；反映机身倾斜程度。
        #     正常行走约 0.3–0.8 rad/s；持续 >1.5 说明姿态不稳定。
        # ==============================================================
        .add_group(group_name="物理观测量", group_name_en="physics_obs")
        .add_panel(name="前向速度对照", name_en="velocity_x_stat", type="stat")
            .add_metric(metrics_name="cmd_vx",
                        expr="avg(obs_cmd_vel_x{})")
            .add_metric(metrics_name="actual_vx",
                        expr="avg(obs_actual_vel_x{})")
            .end_panel()
        .add_panel(name="侧向速度对照", name_en="velocity_y_stat", type="stat")
            .add_metric(metrics_name="cmd_vy",
                        expr="avg(obs_cmd_vel_y{})")
            .add_metric(metrics_name="actual_vy",
                        expr="avg(obs_actual_vel_y{})")
            .end_panel()
        .add_panel(name="偏航速度对照", name_en="velocity_yaw_stat", type="stat")
            .add_metric(metrics_name="cmd_yaw",
                        expr="avg(obs_cmd_yaw{})")
            .add_metric(metrics_name="actual_yaw",
                        expr="avg(obs_actual_yaw{})")
            .end_panel()
        .add_panel(name="速度误差对照", name_en="velocity_error_stat", type="stat")
            .add_metric(metrics_name="vx_error",
                        expr="avg(obs_lin_vel_x_error{})")
            .add_metric(metrics_name="yaw_error",
                        expr="avg(obs_yaw_error{})")
            .end_panel()
        .add_panel(name="前向速度追踪误差", name_en="obs_lin_vel_x_error", type="line")
            .add_metric(metrics_name="obs_lin_vel_x_error",
                        expr="avg(obs_lin_vel_x_error{})")
            .end_panel()
        .add_panel(name="侧向速度追踪误差", name_en="obs_lin_vel_y_error", type="line")
            .add_metric(metrics_name="obs_lin_vel_y_error",
                        expr="avg(obs_lin_vel_y_error{})")
            .end_panel()
        .add_panel(name="实际前向速度", name_en="obs_actual_vel_x", type="line")
            .add_metric(metrics_name="obs_actual_vel_x",
                        expr="avg(obs_actual_vel_x{})")
            .end_panel()
        .add_panel(name="机身高度", name_en="obs_base_height", type="line")
            .add_metric(metrics_name="obs_base_height",
                        expr="avg(obs_base_height{})")
            .end_panel()
        .add_panel(name="pitch roll 角速度", name_en="obs_ang_vel_xy", type="line")
            .add_metric(metrics_name="obs_ang_vel_xy",
                        expr="avg(obs_ang_vel_xy{})")
            .end_panel()
        .end_group()

        .add_group(group_name="真机鲁棒训练", group_name_en="sim2real_training")
        .add_panel(name="安全目标进展", name_en="reward_safe_path_progress", type="line")
            .add_metric(metrics_name="reward_safe_path_progress", expr="avg(reward_safe_path_progress{})")
            .end_panel()
        .add_panel(name="楼梯交界稳定", name_en="reward_stair_transition_stability", type="line")
            .add_metric(metrics_name="reward_stair_transition_stability", expr="avg(reward_stair_transition_stability{})")
            .end_panel()
        .add_panel(name="坡楼识别比例", name_en="rl_phase_terrain_ratio", type="line")
            .add_metric(metrics_name="rl_phase_slope_ratio", expr="avg(rl_phase_slope_ratio{})")
            .add_metric(metrics_name="rl_phase_stairs_ratio", expr="avg(rl_phase_stairs_ratio{})")
            .end_panel()
        .add_panel(name="触地冲击惩罚", name_en="reward_touchdown_impact", type="line")
            .add_metric(metrics_name="reward_touchdown_impact", expr="avg(reward_touchdown_impact{})")
            .end_panel()
        .add_panel(name="力矩余量惩罚", name_en="reward_torque_margin", type="line")
            .add_metric(metrics_name="reward_torque_margin", expr="avg(reward_torque_margin{})")
            .end_panel()
        .add_panel(name="倾斜恢复奖励", name_en="reward_tilt_recovery", type="line")
            .add_metric(metrics_name="reward_tilt_recovery", expr="avg(reward_tilt_recovery{})")
            .end_panel()
        .add_panel(name="姿态惯性风险", name_en="attitude_inertia_hazard", type="line")
            .add_metric(metrics_name="reward_attitude_inertia_hazard", expr="avg(reward_attitude_inertia_hazard{})")
            .end_panel()
        .add_panel(name="持续卡住惩罚", name_en="reward_stuck_duration", type="line")
            .add_metric(metrics_name="reward_stuck_duration", expr="avg(reward_stuck_duration{})")
            .end_panel()
        .add_panel(name="随机化强度", name_en="sim2real_strength", type="line")
            .add_metric(metrics_name="sim2real_strength", expr="avg(sim2real_strength{})")
            .end_panel()
        .add_panel(name="UWB时序异常", name_en="sim2real_uwb_temporal", type="line")
            .add_metric(metrics_name="sim2real_uwb_stale_ratio", expr="avg(sim2real_uwb_stale_ratio{})")
            .add_metric(metrics_name="sim2real_uwb_dropout_ratio", expr="avg(sim2real_uwb_dropout_ratio{})")
            .end_panel()
        .add_panel(name="执行器时序误差", name_en="sim2real_actuator", type="line")
            .add_metric(metrics_name="sim2real_action_delay_ratio", expr="avg(sim2real_action_delay_ratio{})")
            .add_metric(metrics_name="sim2real_action_delay_mean_frames", expr="avg(sim2real_action_delay_mean_frames{})")
            .add_metric(metrics_name="sim2real_action_response_lag", expr="avg(sim2real_action_response_lag{})")
            .add_metric(metrics_name="sim2real_action_gain_error", expr="avg(sim2real_action_gain_error{})")
            .add_metric(metrics_name="sim2real_actuator_strength", expr="avg(sim2real_actuator_strength{})")
            .end_panel()
        .add_panel(name="台阶摆脚学习", name_en="stair_swing_learning", type="line")
            .add_metric(metrics_name="reward_feet_clearance", expr="avg(reward_feet_clearance{})")
            .add_metric(metrics_name="reward_feet_swing_forward", expr="avg(reward_feet_swing_forward{})")
            .end_panel()
        .add_panel(name="跨阶兑现", name_en="stair_commitment", type="line")
            .add_metric(metrics_name="reward_stair_support_transfer", expr="avg(reward_stair_support_transfer{})")
            .add_metric(metrics_name="reward_stair_blocked_duration", expr="avg(reward_stair_blocked_duration{})")
            .end_panel()
        .add_panel(name="地形自适应动作", name_en="terrain_adaptive_motion", type="line")
            .add_metric(metrics_name="reward_flat_speed_lag", expr="avg(reward_flat_speed_lag{})")
            .add_metric(metrics_name="reward_adaptive_action_rate", expr="avg(reward_adaptive_action_rate{})")
            .add_metric(metrics_name="reward_adaptive_lin_vel_z", expr="avg(reward_adaptive_lin_vel_z{})")
            .end_panel()
        .end_group()

        # TrackNav-LBC camera distillation diagnostics.
        .add_group(group_name="LBC蒸馏", group_name_en="lbc_distillation")
        .add_panel(name="特征夹角", name_en="lbc_angle_deg", type="line")
            .add_metric(metrics_name="lbc_angle_deg",
                        expr="avg(lbc_angle_deg{})")
            .end_panel()
        .add_panel(name="余弦相似度", name_en="lbc_cos_sim", type="line")
            .add_metric(metrics_name="lbc_cos_sim",
                        expr="avg(lbc_cos_sim{})")
            .end_panel()
        .add_panel(name="蒸馏损失", name_en="lbc_distill_loss", type="line")
            .add_metric(metrics_name="lbc_distill_loss",
                        expr="avg(lbc_distill_loss{})")
            .end_panel()
        .add_panel(name="加权蒸馏总损失", name_en="lbc_total_loss", type="line")
            .add_metric(metrics_name="lbc_total_loss",
                        expr="avg(lbc_total_loss{})")
            .end_panel()
        .add_panel(name="动作蒸馏误差", name_en="lbc_action_mse", type="line")
            .add_metric(metrics_name="lbc_action_mse",
                        expr="avg(lbc_action_mse{})")
            .end_panel()
        .add_panel(name="特征方向损失", name_en="lbc_cosine_loss", type="line")
            .add_metric(metrics_name="lbc_cosine_loss",
                        expr="avg(lbc_cosine_loss{})")
            .end_panel()
        .add_panel(name="特征距离", name_en="lbc_l2_distance", type="line")
            .add_metric(metrics_name="lbc_l2_distance",
                        expr="avg(lbc_l2_distance{})")
            .end_panel()
        .add_panel(name="时序一致性损失", name_en="lbc_temporal_loss", type="line")
            .add_metric(metrics_name="lbc_temporal_loss",
                        expr="avg(lbc_temporal_loss{})")
            .end_panel()
        .add_panel(name="学生教师特征波动", name_en="lbc_latent_std", type="line")
            .add_metric(metrics_name="lbc_student_std",
                        expr="avg(lbc_student_std{})")
            .add_metric(metrics_name="lbc_teacher_std",
                        expr="avg(lbc_teacher_std{})")
            .end_panel()
        .add_panel(name="蒸馏梯度", name_en="lbc_grad_norm", type="line")
            .add_metric(metrics_name="lbc_grad_norm",
                        expr="avg(lbc_grad_norm{})")
            .end_panel()
        .add_panel(name="学生驱动状态", name_en="lbc_student_drive", type="line")
            .add_metric(metrics_name="lbc_student_drive",
                        expr="avg(lbc_student_drive{})")
            .add_metric(metrics_name="lbc_student_drive_target",
                        expr="avg(lbc_student_drive_target{})")
            .end_panel()
        .add_panel(name="时序回放覆盖", name_en="lbc_sequence_replay", type="line")
            .add_metric(metrics_name="lbc_sequence_replay_student_ratio",
                        expr="avg(lbc_sequence_replay_student_ratio{})")
            .add_metric(metrics_name="lbc_sequence_replay_pure_ratio",
                        expr="avg(lbc_sequence_replay_pure_ratio{})")
            .end_panel()
        .add_panel(name="深度时序扰动", name_en="lbc_depth_temporal_aug", type="line")
            .add_metric(metrics_name="lbc_depth_invalid",
                        expr="avg(lbc_depth_invalid{})")
            .add_metric(metrics_name="lbc_depth_stale",
                        expr="avg(lbc_depth_stale{})")
            .add_metric(metrics_name="lbc_depth_zero",
                        expr="avg(lbc_depth_zero{})")
            .add_metric(metrics_name="lbc_depth_block",
                        expr="avg(lbc_depth_block{})")
            .end_panel()
        .add_panel(name="UWB时序扰动", name_en="lbc_uwb_temporal_aug", type="line")
            .add_metric(metrics_name="lbc_uwb_jump",
                        expr="avg(lbc_uwb_jump{})")
            .add_metric(metrics_name="lbc_uwb_stale",
                        expr="avg(lbc_uwb_stale{})")
            .add_metric(metrics_name="lbc_uwb_dropout",
                        expr="avg(lbc_uwb_dropout{})")
            .add_metric(metrics_name="lbc_uwb_hold",
                        expr="avg(lbc_uwb_hold{})")
            .end_panel()
        .add_panel(name="UWB训练命令", name_en="lbc_uwb_command", type="line")
            .add_metric(metrics_name="lbc_uwb_cmd_vx",
                        expr="avg(lbc_uwb_cmd_vx{})")
            .add_metric(metrics_name="lbc_uwb_cmd_abs_wz",
                        expr="avg(lbc_uwb_cmd_abs_wz{})")
            .end_panel()
        .add_panel(name="LSTM状态范数", name_en="lbc_lstm_state_norm", type="line")
            .add_metric(metrics_name="lbc_lstm_hidden_norm",
                        expr="avg(lbc_lstm_hidden_norm{})")
            .add_metric(metrics_name="lbc_lstm_cell_norm",
                        expr="avg(lbc_lstm_cell_norm{})")
            .end_panel()
        .add_panel(name="学生教师动作幅度", name_en="lbc_action_magnitude", type="line")
            .add_metric(metrics_name="lbc_student_action_abs",
                        expr="avg(lbc_student_action_abs{})")
            .add_metric(metrics_name="lbc_teacher_action_abs",
                        expr="avg(lbc_teacher_action_abs{})")
            .add_metric(metrics_name="lbc_student_action_max",
                        expr="max(lbc_student_action_max{})")
            .end_panel()
        .add_panel(name="动作安全约束", name_en="lbc_action_safety", type="line")
            .add_metric(metrics_name="lbc_action_bound_loss",
                        expr="avg(lbc_action_bound_loss{})")
            .add_metric(metrics_name="lbc_action_slew_loss",
                        expr="avg(lbc_action_slew_loss{})")
            .end_panel()
        .add_panel(name="学生闭环回报", name_en="lbc_closed_loop_reward", type="line")
            .add_metric(metrics_name="lbc_closed_loop_reward",
                        expr="avg(lbc_closed_loop_reward{})")
            .add_metric(metrics_name="lbc_student_closed_loop_reward",
                        expr="avg(lbc_student_closed_loop_reward{})")
            .end_panel()
        .add_panel(name="学生失败超时", name_en="lbc_student_failures", type="line")
            .add_metric(metrics_name="lbc_student_failure_rate",
                        expr="avg(lbc_student_failure_rate{})")
            .add_metric(metrics_name="lbc_student_timeout_rate",
                        expr="avg(lbc_student_timeout_rate{})")
            .end_panel()
        .add_panel(name="真实推进卡滞", name_en="lbc_progress_stuck", type="line")
            .add_metric(metrics_name="lbc_goal_progress_m",
                        expr="avg(lbc_goal_progress_m{})")
            .add_metric(metrics_name="lbc_student_stuck_ratio",
                        expr="avg(lbc_student_stuck_ratio{})")
            .end_panel()
        .add_panel(name="动作分歧", name_en="lbc_action_disagreement", type="line")
            .add_metric(metrics_name="lbc_action_disagreement_mean",
                        expr="avg(lbc_action_disagreement_mean{})")
            .add_metric(metrics_name="lbc_action_disagreement_p95",
                        expr="avg(lbc_action_disagreement_p95{})")
            .end_panel()
        .add_panel(name="教师恢复救援", name_en="lbc_teacher_rescue", type="line")
            .add_metric(metrics_name="lbc_teacher_rescue_ratio",
                        expr="avg(lbc_teacher_rescue_ratio{})")
            .end_panel()
        .add_panel(name="纯学生回合表现",
                   name_en="lbc_pure_student_episodes", type="line")
            .add_metric(metrics_name="lbc_pure_student_episode_count",
                        expr="avg(lbc_pure_student_episode_count{})")
            .add_metric(metrics_name="lbc_pure_student_episode_reward",
                        expr="avg(lbc_pure_student_episode_reward{})")
            .add_metric(metrics_name="lbc_pure_student_episode_length",
                        expr="avg(lbc_pure_student_episode_length{})")
            .end_panel()
        .add_panel(name="纯学生失败超时",
                   name_en="lbc_pure_student_failures", type="line")
            .add_metric(metrics_name="lbc_pure_student_episode_failure_rate",
                        expr="avg(lbc_pure_student_episode_failure_rate{})")
            .add_metric(metrics_name="lbc_pure_student_episode_timeout_rate",
                        expr="avg(lbc_pure_student_episode_timeout_rate{})")
            .end_panel()
        .add_panel(name="Action tail loss",
                   name_en="lbc_action_tail", type="line")
            .add_metric(metrics_name="lbc_action_tail_loss",
                        expr="avg(lbc_action_tail_loss{})")
            .add_metric(metrics_name="lbc_action_overshoot_loss",
                        expr="avg(lbc_action_overshoot_loss{})")
            .end_panel()
        .add_panel(name="Closed loop gate",
                   name_en="lbc_competence_gate", type="line")
            .add_metric(metrics_name="lbc_student_drive_competence_cap",
                        expr="avg(lbc_student_drive_competence_cap{})")
            .add_metric(metrics_name="lbc_student_closed_loop_readiness",
                        expr="avg(lbc_student_closed_loop_readiness{})")
            .add_metric(metrics_name="lbc_student_failure_ema",
                        expr="avg(lbc_student_failure_ema{})")
            .add_metric(metrics_name="lbc_student_action_tail_ema",
                        expr="avg(lbc_student_action_tail_ema{})")
            .end_panel()
        .add_panel(name="Action guard",
                   name_en="lbc_action_guard", type="line")
            .add_metric(metrics_name="lbc_student_action_guard_ratio",
                        expr="avg(lbc_student_action_guard_ratio{})")
            .add_metric(metrics_name="lbc_student_action_guard_margin",
                        expr="avg(lbc_student_action_guard_margin{})")
            .add_metric(metrics_name="lbc_action_disagreement_joint_p99",
                        expr="avg(lbc_action_disagreement_joint_p99{})")
            .end_panel()
        .add_panel(name="Student score",
                   name_en="lbc_student_platform_score", type="line")
            .add_metric(metrics_name="lbc_student_platform_total_score",
                        expr="avg(lbc_student_platform_total_score{})")
            .add_metric(metrics_name="lbc_student_platform_time_score",
                        expr="avg(lbc_student_platform_time_score{})")
            .add_metric(metrics_name="lbc_student_platform_pose_score",
                        expr="avg(lbc_student_platform_pose_score{})")
            .add_metric(metrics_name="lbc_student_platform_energy_score",
                        expr="avg(lbc_student_platform_energy_score{})")
            .end_panel()
        .add_panel(name="Score collector",
                   name_en="lbc_score_collector", type="line")
            .add_metric(metrics_name="lbc_student_platform_score_count",
                        expr="avg(lbc_student_platform_score_count{})")
            .add_metric(metrics_name="lbc_student_platform_collector_reachable",
                        expr="avg(lbc_student_platform_collector_reachable{})")
            .add_metric(metrics_name="lbc_student_platform_delta_valid",
                        expr="avg(lbc_student_platform_delta_valid{})")
            .end_panel()
        .end_group()
        .build()
    )
    return config_dict
