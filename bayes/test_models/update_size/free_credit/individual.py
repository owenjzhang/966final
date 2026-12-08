"""Six independent fits per participant, five blocked test splits plus one descriptive fit."""
from concurrent.futures import ProcessPoolExecutor
from run import BUILD,fit_fold

def fit_person(person):
    for f in range(6):
        if not (BUILD/f"person-{person:02}-fold-{f}.json").exists():
            fit_fold(f,person)
    return person
def main():
    with ProcessPoolExecutor(max_workers=2) as pool:
        for person in pool.map(fit_person,range(30)):
            print(f"Individual {person+1}/30",flush=True)
    from individual_report import summarize
    summarize()
if __name__=="__main__":
    main()
