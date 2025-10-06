"""
Simple script to verify configuration loading works correctly
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from authdet.config import load_config
from rich.console import Console
from rich.table import Table
from rich.panel import Panel
from rich import print as rprint

console = Console()


# Load and display configuration
def main():
    console.print("\n[bold blue]Loading Configuration...[/bold blue]\n")
    
    try:
        config_path = Path("configs/experiment.yaml")
        config = load_config(config_path)
        
        console.print(f"Configuration loaded successfully from: {config_path}\n")
        
        # Display key settings
        console.print(Panel.fit(
            f"Project: {config.project_name}\n"
            f"Seed: {config.seed}\n"
            f"Dataset: {config.dataset.name} ({config.dataset.version})",
            title="Experiment Info",
            border_style="green"
        ))
        
        # Dataset info
        table = Table(title="Dataset Configuration", show_header=True, header_style="bold cyan")
        table.add_column("Setting", style="cyan")
        table.add_column("Value", style="white")
        
        table.add_row("Date Range", f"{config.dataset.date_range[0]} to {config.dataset.date_range[1]}")
        table.add_row("Timezone", config.dataset.timezone)
        table.add_row("Raw Path", config.dataset.path_raw)
        
        console.print(table)
        console.print()
        
        # Synthetic attacks
        if config.synthetic.enable:
            table = Table(title="Synthetic Attack Scenarios", show_header=True, header_style="bold yellow")
            table.add_column("Scenario", style="yellow")
            table.add_column("Enabled", style="white")
            table.add_column("Count", justify="right")
            table.add_column("Rate/min", justify="right")
            table.add_column("Duration (min)", justify="right")
            
            for name, scenario in config.synthetic.scenarios.items():
                table.add_row(
                    name,
                    "✓" if scenario.enabled else "✗",
                    str(scenario.count),
                    f"{scenario.rate_per_min:.1f}",
                    str(scenario.duration_min)
                )
            
            console.print(table)
            console.print()
        
        # Feature engineering
        console.print(Panel.fit(
            f"Time Windows: {', '.join(map(str, config.features.windows_seconds))} seconds\n"
            f"Temporal Features: {len(config.features.temporal)}\n"
            f"Behavioral Features: {len(config.features.behavioral)}\n"
            f"[bold]Temporal Encoding:[/bold] {len(config.features.temporal_encoding)}",
            title="Feature Engineering",
            border_style="magenta"
        ))
        
        # Detectors
        table = Table(title="Detector Configuration", show_header=True, header_style="bold red")
        table.add_column("Type", style="red")
        table.add_column("Name", style="white")
        table.add_column("Details")
        
        for name, rule_cfg in config.detectors.rules.items():
            details = f"window={rule_cfg.window_s}s, threshold={rule_cfg.threshold}"
            table.add_row("Rule", name, details)
        
        for name, ml_cfg in config.detectors.ml.items():
            details = f"n_estimators={ml_cfg.n_estimators}"
            table.add_row("ML", name, details)
        
        console.print(table)
        console.print()
        
        # Evaluation
        console.print(Panel.fit(
            f"Split Method: {config.splits.method}\n"
            f"Train/Val/Test: {config.splits.train_days}/{config.splits.validation_days}/{config.splits.test_days} days\n"
            f"FP Target: {config.calibration.target_fp_per_hour} per hour\n"
            f"Bootstrap: {config.evaluation.bootstrap.n_iterations} iterations",
            title="Evaluation Settings",
            border_style="blue"
        ))
        
        console.print("\n[bold green]Configuration is valid and ready to use![/bold green]\n")
        
        return 0
        
    except FileNotFoundError as e:
        console.print(f"[bold red]Error:[/bold red] {e}")
        return 1
        
    except Exception as e:
        console.print(f"[bold red]Configuration error:[/bold red] {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())

