def pytest_configure(config):
    config.addinivalue_line(
        "markers", "slow: long-running training or simulator integration"
    )
