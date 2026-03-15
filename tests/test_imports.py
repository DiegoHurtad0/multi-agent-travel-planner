def test_package_import():
    import travel_planner_agent
    from travel_planner_agent.config import load_all_configs
    assert travel_planner_agent is not None
