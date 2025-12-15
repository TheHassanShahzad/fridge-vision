import pandas as pd
import argparse

def truncate_csv(input_file, output_file=None, n_rows=1000):
    """
    Truncate a large CSV file to keep only the first n_rows rows.
    
    Args:
        input_file (str): Path to the input CSV file
        output_file (str, optional): Path to save the truncated CSV. 
                                     If None, overwrites the input file.
        n_rows (int): Number of rows to keep (default: 1000)
    """
    print(f"Reading CSV file: {input_file}")
    
    # Read only the first n_rows rows
    df = pd.read_csv(input_file, nrows=n_rows)
    
    # Determine output file path
    if output_file is None:
        output_file = input_file
        print(f"Overwriting original file with first {n_rows} rows")
    else:
        print(f"Saving to: {output_file}")
    
    # Save the truncated dataframe
    df.to_csv(output_file, index=False)
    
    print(f"✓ Successfully saved first {len(df)} rows to {output_file}")
    print(f"Original file size reduced to {len(df)} rows")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Truncate a CSV file to keep only the first N rows")
    parser.add_argument("input_csv", help="Path to the input CSV file")
    parser.add_argument("-o", "--output", help="Output CSV file path (optional, defaults to overwriting input)")
    parser.add_argument("-n", "--num-rows", type=int, default=1000, 
                       help="Number of rows to keep (default: 1000)")
    
    args = parser.parse_args()
    
    truncate_csv(args.input_csv, args.output, args.num_rows)