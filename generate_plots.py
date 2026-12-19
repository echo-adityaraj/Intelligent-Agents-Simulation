import csv
import matplotlib.pyplot as plt

def generate_plots():
    data = []
    with open('pacman_agent_results.csv', 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            data.append(row)

    agents = sorted(list(set(row['agent'] for row in data)))
    
    scores_by_agent = {agent: [] for agent in agents}
    steps_by_agent = {agent: [] for agent in agents}
    
    for row in data:
        scores_by_agent[row['agent']].append(float(row['score']))
        # Use float() then int() or just float() to handle potential decimals in steps
        steps_by_agent[row['agent']].append(float(row['steps']))
    
    # Plot Scores
    plt.figure(figsize=(10, 6))
    plt.boxplot([scores_by_agent[a] for a in agents], labels=agents, showmeans=True)
    plt.title('Pacman Scores by Agent (All Difficulties)')
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig('boxplot_score.png', dpi=150)
    plt.close()
    
    # Plot Steps
    plt.figure(figsize=(10, 6))
    plt.boxplot([steps_by_agent[a] for a in agents], labels=agents, showmeans=True)
    plt.title('Pacman Steps by Agent (All Difficulties)')
    plt.xticks(rotation=35)
    plt.tight_layout()
    plt.savefig('boxplot_steps.png', dpi=150)
    plt.close()
    
    print(f"Plots saved. Agents: {len(agents)}, Rows: {len(data)}")

if __name__ == "__main__":
    generate_plots()
