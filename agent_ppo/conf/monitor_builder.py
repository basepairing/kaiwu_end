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
    # Note: this builder only keeps metrics that are unique to algorithm training
    # (loss-series metrics, episode_reward, track traversal progress).
    # Other reward_* metrics (velocity tracking, posture, gait, navigation rewards, etc.)
    # are rendered by the project-side tools/conf/monitor_default.yaml and
    # tools/conf/monitor_default_track.yaml, and are no longer redefined here,
    # to avoid duplicated panels with the same name in the final merged dashboard.
    #
    # 注意：本 builder 只保留算法训练独有的指标（loss 类、episode_reward、赛道穿越进度）。
    # 其余 reward_* 指标（速度跟踪、姿态、步态、导航奖励等）由项目侧
    # tools/conf/monitor_default.yaml 与 tools/conf/monitor_default_track.yaml 负责展示，
    # 这里不再重复定义，避免最终合并后的监控面板出现同名指标重复绘制。

    Returns:
        dict: monitor configuration dictionary
        返回值：监控配置字典
    """
    monitor = MonitorConfigBuilder()

    config_dict = (
        monitor.title("四足机器人导航")
        # ==============================================================
        # Group 1: Algorithm training loss metrics (unique to this builder, not covered by yaml)
        # Group 1: 算法训练损失指标（本 builder 独有，yaml 未覆盖）
        # ==============================================================
        .add_group(
            group_name="算法指标",
            group_name_en="algorithm",
        )
        .add_panel(
            name="总损失",
            name_en="total_loss",
            type="line",
        )
        .add_metric(
            metrics_name="total_loss",
            expr="avg(total_loss{})",
        )
        .end_panel()
        .add_panel(
            name="价值损失",
            name_en="value_loss",
            type="line",
        )
        .add_metric(
            metrics_name="value_loss",
            expr="avg(value_loss{})",
        )
        .end_panel()
        .add_panel(
            name="策略损失",
            name_en="policy_loss",
            type="line",
        )
        .add_metric(
            metrics_name="policy_loss",
            expr="avg(policy_loss{})",
        )
        .end_panel()
        .add_panel(
            name="熵损失",
            name_en="entropy_loss",
            type="line",
        )
        .add_metric(
            metrics_name="entropy_loss",
            expr="avg(entropy_loss{})",
        )
        .end_panel()
        .end_group()
        # ==============================================================
        # Group 2: Reward metrics (examples, players can add more reward panels as needed)
        # Group 2: Reward 指标（示例，选手可按需补充更多 reward 面板）
        # ==============================================================
        .add_group(group_name="奖励指标", group_name_en="reward")
        .add_panel(name="线速度跟踪奖励", name_en="reward_track_lin_vel_xy", type="line")
            .add_metric(metrics_name="reward_track_lin_vel_xy",
                        expr="avg(reward_track_lin_vel_xy{})")
            .end_panel()
        .add_panel(name="Goal progress", name_en="reward_path_progress", type="line")
            .add_metric(metrics_name="reward_path_progress", expr="avg(reward_path_progress{})")
            .end_panel()
        .add_panel(name="Bearing progress", name_en="reward_bearing_progress", type="line")
            .add_metric(metrics_name="reward_bearing_progress", expr="avg(reward_bearing_progress{})")
            .end_panel()
        .add_panel(name="Goal reached", name_en="reward_reach_goal", type="line")
            .add_metric(metrics_name="reward_reach_goal", expr="avg(reward_reach_goal{})")
            .end_panel()
        .add_panel(name="Settled goal", name_en="reward_settled_goal", type="line")
            .add_metric(metrics_name="reward_settled_goal", expr="avg(reward_settled_goal{})")
            .end_panel()
        .add_panel(name="Sustained stuck", name_en="reward_stuck", type="line")
            .add_metric(metrics_name="reward_stuck", expr="avg(reward_stuck{})")
            .end_panel()
        .add_panel(name="Unsafe tilt", name_en="reward_unsafe_tilt", type="line")
            .add_metric(metrics_name="reward_unsafe_tilt", expr="avg(reward_unsafe_tilt{})")
            .end_panel()
        .add_panel(name="Goal braking", name_en="reward_goal_braking", type="line")
            .add_metric(metrics_name="reward_goal_braking", expr="avg(reward_goal_braking{})")
            .end_panel()
        .add_panel(name="Failure termination", name_en="reward_termination", type="line")
            .add_metric(metrics_name="reward_termination", expr="avg(reward_termination{})")
            .end_panel()
        .end_group()
        .add_group(group_name="鲁棒性课程", group_name_en="robustness")
        .add_panel(name="Robustness phase", name_en="robustness_phase", type="line")
            .add_metric(metrics_name="robustness_phase", expr="avg(robustness_phase{})")
            .end_panel()
        .add_panel(name="UWB stale ratio", name_en="robustness_stale_ratio", type="line")
            .add_metric(metrics_name="robustness_stale_ratio", expr="avg(robustness_stale_ratio{})")
            .end_panel()
        .add_panel(name="Action delay ratio", name_en="robustness_delay_ratio", type="line")
            .add_metric(metrics_name="robustness_delay_ratio", expr="avg(robustness_delay_ratio{})")
            .end_panel()
        .add_panel(name="Action gain error", name_en="robustness_gain_error", type="line")
            .add_metric(metrics_name="robustness_gain_error", expr="avg(robustness_gain_error{})")
            .end_panel()
        .add_panel(name="进度能力均值", name_en="robustness_ema_path_progress", type="line")
            .add_metric(metrics_name="robustness_ema_path_progress",
                        expr="avg(robustness_ema_path_progress{})")
            .end_panel()
        .add_panel(name="跟踪能力均值", name_en="robustness_ema_track_reward", type="line")
            .add_metric(metrics_name="robustness_ema_track_reward",
                        expr="avg(robustness_ema_track_reward{})")
            .end_panel()
        .add_panel(name="升级连续轮数", name_en="robustness_promotion_streak", type="line")
            .add_metric(metrics_name="robustness_promotion_streak",
                        expr="avg(robustness_promotion_streak{})")
            .end_panel()
        .add_panel(name="回退连续轮数", name_en="robustness_regression_streak", type="line")
            .add_metric(metrics_name="robustness_regression_streak",
                        expr="avg(robustness_regression_streak{})")
            .end_panel()
        .end_group()
        .build()
    )
    return config_dict
