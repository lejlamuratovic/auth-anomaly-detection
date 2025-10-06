#!/usr/bin/env python3
"""
Load and clean authentication logs

This script:
1. Loads raw LANL authentication logs
2. Cleans and validates data
3. Validates against AuthEvent schema
4. Saves to interim storage
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

import typer
from rich.console import Console
from rich.table import Table
from rich.progress import track
import pandas as pd

from authdet.config import load_config
from authdet.io.loaders import load_dataset, save_interim_data
from authdet.preprocessing.clean import clean_dataset
from authdet.schema.validation import validate_auth_events

console = Console()
app = typer.Typer()


@app.command()
def prepare(
    config: str = typer.Option("configs/experiment.yaml", help="Path to experiment config"),
    nrows: int = typer.Option(None, help="Limit rows for testing (None = all)"),
    output: str = typer.Option(None, help="Output path (default: data/interim/clean_events.parquet)"),
):
    # Load, clean, and validate authentication logs
    console.print("\n[bold cyan]Data Preparation Pipeline[/bold cyan]\n")
    
    # Load configuration
    console.print("Loading configuration...", style="yellow")
    cfg = load_config(config)
    console.print(f"Loaded config: {cfg.project_name}", style="green")
    
    # 2. Load raw data
    console.print(f"\nLoading raw data from {cfg.dataset.path_raw}...", style="yellow")
    if nrows:
        console.print(f"(Limited to {nrows:,} rows for testing)")
    
    try:
        df_raw = load_dataset(cfg.dataset.model_dump(), nrows=nrows)
        console.print(f"Loaded {len(df_raw):,} raw events", style="green")
    except FileNotFoundError as e:
        console.print(f"\n[bold red]Error:[/bold red] {e}")
        raise typer.Exit(1)
    
    # Show sample
    console.print("\nSample of raw data:")
    print_sample(df_raw.head(3))
    
    console.print("\nCleaning data...", style="yellow")
    df_clean, quality_report = clean_dataset(df_raw, cfg.dataset.model_dump())
    console.print(f"Cleaned dataset: {len(df_clean):,} events", style="green")
    
    # Print quality report
    print_quality_report(quality_report)
    
    # 4. Validate schema
    console.print("\nValidating data schema...", style="yellow")
    try:
        df_validated = validate_auth_events(df_clean)
        console.print(f"Schema validation passed", style="green")
    except Exception as e:
        console.print(f"[bold red]❌ Schema validation failed:[/bold red]", style="red")
        console.print(f"   {e}")
        raise typer.Exit(1)
    
    # 5. Save to interim storage
    output_path = output or "data/interim/clean_events.parquet"
    output_path = Path(output_path)
    
    console.print(f"\nSaving to {output_path}...", style="yellow")
    save_interim_data(df_validated, output_path)
    console.print(f"Saved {len(df_validated):,} events", style="green")
    
    # Final summary
    console.print("\n[bold green]Data preparation complete![/bold green]\n")
    
    summary_table = Table(title="Summary", show_header=False)
    summary_table.add_column("Metric", style="cyan")
    summary_table.add_column("Value", style="white")
    
    summary_table.add_row("Raw events", f"{len(df_raw):,}")
    summary_table.add_row("Cleaned events", f"{len(df_clean):,}")
    summary_table.add_row("Retention rate", f"{len(df_clean)/len(df_raw)*100:.2f}%")
    summary_table.add_row("Date range", f"{quality_report['date_range'][0]} to {quality_report['date_range'][1]}")
    summary_table.add_row("Unique users", f"{quality_report['unique_users']:,}")
    summary_table.add_row("Unique IPs", f"{quality_report['unique_ips']:,}")
    summary_table.add_row("Output", str(output_path))
    
    console.print(summary_table)
    console.print()


# Print sample of DataFrame in a table
def print_sample(df: pd.DataFrame):
    table = Table(show_header=True, header_style="bold magenta")
    
    for col in df.columns[:8]:
        table.add_column(col, style="dim")
    
    for _, row in df.iterrows():
        table.add_row(*[str(row[col])[:30] for col in df.columns[:8]])
    
    console.print(table)


# Print data quality report
def print_quality_report(report: dict):
    table = Table(title="Data Quality Report", show_header=True, header_style="bold cyan")
    table.add_column("Metric", style="yellow")
    table.add_column("Value", style="white")
    
    table.add_row("Total events", f"{report['total_events']:,}")
    table.add_row("Date range", f"{report['date_range'][0]} to {report['date_range'][1]}")
    table.add_row("Unique users", f"{report['unique_users']:,}")
    table.add_row("Unique IPs", f"{report['unique_ips']:,}")
    
    # Event type distribution
    for event_type, count in report['event_type_distribution'].items():
        pct = count / report['total_events'] * 100
        table.add_row(f"  {event_type}", f"{count:,} ({pct:.1f}%)")
    
    # Cleaning stats
    if report['cleaning_stats']:
        table.add_row("", "")
        table.add_row("[bold]Cleaning Statistics[/bold]", "")
        for key, value in report['cleaning_stats'].items():
            table.add_row(f"  {key}", f"{value:,}")
    
    console.print(table)

if __name__ == "__main__":
    app()
